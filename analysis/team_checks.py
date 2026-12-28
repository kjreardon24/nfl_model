"""Check the user's eye-test opinions against 2026 play-by-play + FTN charting."""
import os
import numpy as np
import pandas as pd

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
p = pd.read_parquet(os.path.join(D, "pbp_2026.parquet"))
p = p[(p.season_type == "REG")]
f = pd.read_parquet(os.path.join(D, "ftn_2026.parquet"))
p = p.merge(f[["nflverse_game_id", "nflverse_play_id", "n_defense_box", "is_interception_worthy",
               "is_qb_out_of_pocket", "n_blitzers", "is_drop"]],
            left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "nflverse_play_id"], how="left")
plays = p[p.epa.notna() & ((p["pass"] == 1) | (p.rush == 1))].copy()
runs = plays[(plays.rush == 1) & (plays.qb_scramble != 1)].copy()
runs["stuff"] = (runs.yards_gained <= 0).astype(int)
db = plays[plays["pass"] == 1].copy()
db["pressure"] = ((db.sack == 1) | (db.qb_hit == 1)).astype(int)

def rank(s, ascending=False):
    return s.rank(ascending=ascending).astype(int)

# ---- unit table, all teams
u = pd.DataFrame({
    "off_pass": db.groupby("posteam").epa.mean(), "off_rush": runs.groupby("posteam").epa.mean(),
    "def_pass": db.groupby("defteam").epa.mean(), "def_rush": runs.groupby("defteam").epa.mean(),
    "def_stuff": runs.groupby("defteam").stuff.mean(), "off_stuffed": runs.groupby("posteam").stuff.mean(),
    "def_press": db.groupby("defteam").pressure.mean(), "off_press_allowed": db.groupby("posteam").pressure.mean(),
})
r = pd.DataFrame({c: rank(u[c], ascending=c.startswith("def_") and c not in ("def_stuff", "def_press")
                  or c in ("off_stuffed", "off_press_allowed")) for c in u})
print("Unit ranks (1 = best in NFL)\n", r.loc[["ARI", "BAL", "BUF"]].to_string())

# ---- ARI
print("\n=== ARI ===")
a = db[db.posteam == "ARI"]
print(a.groupby("passer_player_name").agg(dropbacks=("epa", "size"), epa=("epa", "mean")).query("dropbacks>20").round(3).to_string())
tg = a[a.receiver_player_name.notna()]
tg = tg.assign(rec=np.where(tg.receiver_player_name.str.contains("McBride"), "McBride", "everyone else"))
print(tg.groupby("rec").agg(targets=("epa", "size"), epa_per_target=("epa", "mean")).round(3).to_string())
print(f"League avg EPA/target: {db[db.receiver_player_name.notna()].epa.mean():+.3f}")

# ---- BAL
print("\n=== BAL ===")
b = db[db.posteam == "BAL"]
print(b.groupby("passer_player_name").agg(dropbacks=("epa", "size"), epa=("epa", "mean"),
      yds_per_game=("passing_yards", lambda s: s.sum() / b.game_id.nunique()),
      sack_rate=("sack", "mean"), scrambles=("qb_scramble", "sum")).query("dropbacks>20").round(3).to_string())
print(f"League sack rate {db.sack.mean():.3f}")
h = runs[runs.rusher_player_name == "D.Henry"].copy()
print(f"Henry: {len(h)} runs, EPA/run {h.epa.mean():+.3f}, YPC {h.yards_gained.mean():.1f}, stuffed {h.stuff.mean():.0%} "
      f"(league RB stuffed {runs.stuff.mean():.0%})")
print(f"  Henry when NOT stuffed: YPC {h[h.stuff==0].yards_gained.mean():.1f}, EPA {h[h.stuff==0].epa.mean():+.3f};"
      f"  league not-stuffed YPC {runs[runs.stuff==0].yards_gained.mean():.1f}")
# Henry by opponent run-stuff rate (season, excluding BAL games)
def_stuff = runs[runs.posteam != "BAL"].groupby("defteam").stuff.mean()
hg = h.groupby(["game_id", "defteam"]).agg(runs=("epa", "size"), epa=("epa", "mean"), ypc=("yards_gained", "mean"),
                                          stuffed=("stuff", "mean")).reset_index()
hg["opp_def_stuff"] = hg.defteam.map(def_stuff)
print(hg.sort_values("opp_def_stuff").round(3).to_string(index=False))
print(f"  corr(opp stuff rate, Henry EPA/run) = {hg.opp_def_stuff.corr(hg.epa):+.2f}")
# league-wide: does a defense's stuff rate predict RB rushing EPA against it? and for Henry-style backs?
rg = runs.groupby(["game_id", "posteam", "defteam"]).agg(n=("epa", "size"), epa=("epa", "mean")).reset_index()
rg["opp_def_stuff"] = rg.defteam.map(runs.groupby("defteam").stuff.mean())
sl = np.polyfit(rg.opp_def_stuff, rg.epa, 1, w=rg.n)[0]
sd = runs.groupby("defteam").stuff.mean().std()
print(f"  league: +1 SD in defense stuff rate ({sd:.1%}) -> {sl*sd:+.3f} rush EPA/play for opponents")
hs = np.polyfit(hg.opp_def_stuff, hg.epa, 1, w=hg.runs)[0]
print(f"  Henry: +1 SD in defense stuff rate -> {hs*sd:+.3f} EPA/run (x{h.groupby('game_id').size().mean():.0f} runs/game)")
# BAL defense by half / game state
bd = plays[plays.defteam == "BAL"]
print("BAL def EPA/play by quarter:", bd.groupby("qtr").epa.mean().round(3).to_dict())
print("League def EPA/play by quarter:", plays.groupby("qtr").epa.mean().round(3).to_dict())
bd2 = bd.assign(state=pd.cut(-bd.score_differential, [-99, -8.5, 8.5, 99], labels=["BAL trailing 9+", "within 8", "BAL leading 9+"]))
lg = plays.assign(state=pd.cut(-plays.score_differential, [-99, -8.5, 8.5, 99], labels=["BAL trailing 9+", "within 8", "BAL leading 9+"]))
print("BAL def EPA by game state:", bd2.groupby("state", observed=True).epa.mean().round(3).to_dict(),
      "| league:", lg.groupby("state", observed=True).epa.mean().round(3).to_dict())

# ---- BUF
print("\n=== BUF ===")
al = db[db.passer_player_name == "J.Allen"]
wk = al.groupby("week").agg(att=("pass_attempt", "sum"), td=("pass_touchdown", "sum"), int_=("interception", "sum"),
                            int_worthy=("is_interception_worthy", "sum"), epa=("epa", "mean"))
print(wk.round(3).to_string())
for lbl, wks in [("weeks 1-8", range(1, 9)), ("weeks 9-12", range(9, 13))]:
    s = wk.loc[wk.index.isin(wks)]
    print(f"  Allen {lbl}: TD {s.td.sum()} INT {s.int_.sum()} INT-worthy {s.int_worthy.sum()} EPA/db {al[al.week.isin(wks)].epa.mean():+.3f}")
bt = db[(db.posteam == "BUF") & db.receiver_player_name.notna()]
gt = bt.groupby("game_id").size()
for name in ["D.Moore", "D.Kincaid"]:
    x = bt[bt.receiver_player_name == name]
    share = x.groupby("game_id").size().reindex(gt.index, fill_value=0) / gt
    print(f"  {name}: {len(x)} targets, {share.mean():.0%} share, EPA/target {x.epa.mean():+.3f}; "
          f"share wk1-8 {share[[g for g in gt.index if int(g.split('_')[1])<=8]].mean():.0%}, wk9-12 {share[[g for g in gt.index if int(g.split('_')[1])>=9]].mean():.0%}")
print(f"  other BUF targets EPA/target {bt[~bt.receiver_player_name.isin(['D.Moore','D.Kincaid'])].epa.mean():+.3f}")
g = pd.read_csv(os.path.join(D, "games.csv")); g = g[(g.season == 2026) & g.result.notna() & (g.game_type == "REG")]
bg = g[(g.home_team == "BUF") | (g.away_team == "BUF")].copy()
bg["opp"] = np.where(bg.home_team == "BUF", bg.away_team, bg.home_team)
bg["pts_for"] = np.where(bg.home_team == "BUF", bg.home_score, bg.away_score)
bg["pts_allowed"] = np.where(bg.home_team == "BUF", bg.away_score, bg.home_score)
bg["opp_off_epa_rank"] = bg.opp.map(rank(plays.groupby("posteam").epa.mean()))
both = bt[bt.receiver_player_name.isin(["D.Moore", "D.Kincaid"])].groupby("game_id").agg(mk_tgts=("epa", "size"), mk_epa=("epa", "sum"))
bg = bg.set_index("game_id").join(both).fillna({"mk_tgts": 0, "mk_epa": 0})
print(bg[["week", "opp", "opp_off_epa_rank", "pts_for", "pts_allowed", "mk_tgts", "mk_epa"]].round(1).to_string())
print(f"  corr(Moore+Kincaid total EPA, BUF points) = {bg.mk_epa.corr(bg.pts_for):+.2f}")
bdf = plays[plays.defteam == "BUF"]
for lbl, wks in [("weeks 1-8", range(1, 9)), ("weeks 9-12", range(9, 13))]:
    x = bdf[bdf.week.isin(wks)]
    opp_season = plays.groupby("posteam").epa.mean()
    exp = x.posteam.map(opp_season).mean()
    print(f"  BUF def {lbl}: EPA/play allowed {x.epa.mean():+.3f}; those offenses' season avg {exp:+.3f} -> BUF effect {x.epa.mean()-exp:+.3f}")
lg_all = pd.concat([g.home_score, g.away_score])
print(f"  BUF games allowing 30+: {(bg.pts_allowed>=30).sum()}/{len(bg)}; league rate {(lg_all>=30).mean():.0%}")
