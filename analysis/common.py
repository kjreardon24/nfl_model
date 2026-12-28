import os, numpy as np, pandas as pd
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
p = pd.read_parquet(os.path.join(D, "pbp_2026.parquet")); p = p[p.season_type == "REG"]
f = pd.read_parquet(os.path.join(D, "ftn_2026.parquet"))
p = p.merge(f[["nflverse_game_id", "nflverse_play_id", "is_qb_out_of_pocket", "is_interception_worthy", "is_drop",
               "is_catchable_ball", "is_throw_away", "n_pass_rushers"]],
            left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "nflverse_play_id"], how="left")
roster = pd.read_csv(os.path.join(D, "roster_2026.csv"))
pos = roster.drop_duplicates("gsis_id").set_index("gsis_id").position
pl = p[p.epa.notna() & ((p["pass"] == 1) | (p.rush == 1))].copy()
db = pl[pl["pass"] == 1].copy(); db["pressure"] = ((db.sack == 1) | (db.qb_hit == 1)).astype(int)
runs = pl[(pl.rush == 1) & (pl.qb_scramble != 1)].copy(); runs["stuff"] = (runs.yards_gained <= 0).astype(int)
tg = db[db.receiver_player_id.notna()].copy(); tg["pos"] = tg.receiver_player_id.map(pos)
games = pd.read_csv(os.path.join(D, "games.csv")); games = games[(games.season == 2026) & (games.game_type == "REG")]
rk = lambda s, asc=False: s.rank(ascending=asc).astype(int)
z = lambda s: (s - s.mean()) / s.std()
QB = db.groupby("passer_player_name").filter(lambda d: len(d) > 150)
opp_off = pl.groupby("posteam").epa.mean(); opp_def = pl.groupby("defteam").epa.mean()

def qb_report(name):
    q = db[db.passer_player_name == name]
    lgp = QB.groupby("pressure").epa.mean(); qp = q.groupby("pressure").epa.mean()
    pr = db.groupby("defteam").pressure.mean()
    g = q.groupby(["week", "defteam"]).agg(n=("epa", "size"), epa=("epa", "mean")).reset_index(); g["z"] = g.defteam.map(z(pr))
    qg = QB.groupby(["game_id", "passer_player_name", "defteam"]).agg(n=("epa", "size"), epa=("epa", "mean")).reset_index(); qg["z"] = qg.defteam.map(z(pr))
    pq = q[q.pressure == 1]
    print(f"{name}: {len(q)} db, EPA {q.epa.mean():+.3f} (rank {rk(QB.groupby('passer_player_name').epa.mean()).get(name, '-')} of {QB.passer_player_name.nunique()}), "
          f"clean {qp.get(0, np.nan):+.3f} (lg {lgp[0]:+.3f}), pressured {qp.get(1, np.nan):+.3f} (lg {lgp[1]:+.3f}), pressure rate {q.pressure.mean():.0%} (lg {QB.pressure.mean():.0%}); "
          f"per +1SD opp pressure {np.polyfit(g.z, g.epa, 1, w=g.n)[0]:+.3f} (lg {np.polyfit(qg.z, qg.epa, 1, w=qg.n)[0]:+.3f}); "
          f"sack% {q.sack.mean():.1%} (lg {QB.sack.mean():.1%}), throwaway% {q.is_throw_away.mean():.1%} (lg {QB.is_throw_away.mean():.1%}), {len(q)/q.game_id.nunique():.0f} db/g")
    return q

def rec_table(team, min_t=15):
    t = tg[tg.posteam == team]
    out = t.groupby(["receiver_player_name", "pos"]).agg(tgts=("epa", "size"), share=("epa", lambda s: len(s) / len(t)), epa=("epa", "mean"),
        yac=("yards_after_catch", "mean"), drops=("is_drop", "sum"), yds=("receiving_yards", "sum")).query("tgts>=@min_t").sort_values("tgts", ascending=False)
    allwr = tg[tg.pos.isin(["WR", "TE"])].groupby("receiver_player_name").epa.agg(["mean", "size"]).query("size>=40")["mean"]
    out["epa_rank_of_%d" % len(allwr)] = [rk(allwr).get(n, "-") for n, _ in out.index]
    return out.round(3)

def def_split(team, mask, label):
    d = pl[(pl.defteam == team) & mask]
    if d.empty: return
    exp = d.posteam.map(opp_off).mean()
    dbx = d[d["pass"] == 1]
    print(f"  {team} D {label}: {d.game_id.nunique()} g, EPA/play {d.epa.mean():+.3f}, opp-adj {d.epa.mean()-exp:+.3f}, "
          f"pass {dbx.epa.mean():+.3f}, pressure {((dbx.sack==1)|(dbx.qb_hit==1)).mean():.0%}")

def team_games(team):
    g = games[((games.home_team == team) | (games.away_team == team)) & games.result.notna()].copy()
    g["opp"] = np.where(g.home_team == team, g.away_team, g.home_team)
    g["venue"] = np.where(g.home_team == team, "home", "away")
    g["pf"] = np.where(g.home_team == team, g.home_score, g.away_score); g["pa"] = np.where(g.home_team == team, g.away_score, g.home_score)
    return g[["week", "weekday", "opp", "venue", "pf", "pa"]]

def player_weeks(full_name):
    ids = roster[roster.full_name == full_name].gsis_id.unique()
    cols = [c for c in p.columns if c.endswith("player_id")]
    m = p[cols].isin(ids).any(axis=1)
    return sorted(p[m].week.unique()), ids

PRESS_COLS = [c for c in ["sack_player_id", "half_sack_1_player_id", "half_sack_2_player_id",
                          "qb_hit_1_player_id", "qb_hit_2_player_id"] if c in p.columns]

def ids_of(full_name):
    return roster[roster.full_name == full_name].gsis_id.unique()

def weeks_by_team(full_name):
    ids = ids_of(full_name); cols = [c for c in p.columns if c.endswith("player_id")]
    x = p[p[cols].isin(ids).any(axis=1)]
    # team = whichever side he is on: offense if his id is in an offensive column, else defense
    return x.groupby("week").apply(lambda d: d.posteam.mode().iloc[0] if d.filter(regex="^(passer|rusher|receiver)_player_id").isin(ids).any().any() else d.defteam.mode().iloc[0]).to_dict()

def split_by_opp(d, stat, label, n=3, weight=None):
    """Mean EPA of rows d split into n buckets by opponent-defense stat (Series indexed by team)."""
    q = d.assign(b=d.defteam.map(pd.qcut(stat.rank(method="first"), n, labels=[f"{label} low", "mid", f"{label} high"][:n] if n == 3 else None)))
    return q.groupby("b", observed=True).agg(plays=("epa", "size"), epa=("epa", "mean"))

def qb_weeks(team):
    d = db[db.posteam == team]
    t = d.groupby(["week", "passer_player_name"]).size().unstack(fill_value=0)
    return t.loc[:, t.sum() >= 5]

def qb_by_team(team):
    d = db[db.posteam == team]
    return d.groupby("passer_player_name").agg(db=("epa", "size"), epa=("epa", "mean"), cpoe=("cpoe", "mean"), sack=("sack", "mean"),
            weeks=("week", lambda w: f"{w.min()}-{w.max()}")).query("db>=10").round(3)

NT = pl[(pl.interception != 1) & (pl.fumble_lost != 1)]
SOS_D = pl.groupby("defteam").apply(lambda x: x.groupby("game_id").posteam.first().map(opp_off).mean())
def drank(t):
    return (f"{t} D: rank {rk(opp_def, True)[t]}, opp-adj {rk(opp_def - SOS_D, True)[t]}, excl TO {rk(NT.groupby('defteam').epa.mean(), True)[t]}, "
            f"pass {rk(db.groupby('defteam').epa.mean(), True)[t]}, run {rk(runs.groupby('defteam').epa.mean(), True)[t]}, pressure {rk(db.groupby('defteam').pressure.mean())[t]}")
def orank(t):
    return f"{t} O: rank {rk(opp_off)[t]}, pass {rk(db.groupby('posteam').epa.mean())[t]}, rush {rk(runs.groupby('posteam').epa.mean())[t]}"
def rb(n, team=None):
    r = runs[(runs.rusher_player_name == n) & ((runs.posteam == team) if team else True)]
    t = tg[(tg.receiver_player_name == n) & ((tg.posteam == team) if team else True)]
    return (f"{n}: {len(r)} runs EPA {r.epa.mean():+.3f} success {r.success.mean():.0%} YPC {r.yards_gained.mean():.1f} | "
            f"{len(t)} tgts EPA/tgt {t.epa.mean():+.3f} YAC {t.yards_after_catch.mean():.1f}  (lg RB run {runs.epa.mean():+.3f}, RB tgt {tg[tg.pos=='RB'].epa.mean():+.3f})")
