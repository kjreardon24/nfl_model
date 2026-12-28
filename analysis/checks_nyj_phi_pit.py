import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
# point differential / record vs efficiency for all teams
recs = []
for t in sorted(pl.posteam.unique()):
    g = team_games(t); w = (g.pf > g.pa).sum() + 0.5 * (g.pf == g.pa).sum()
    close = g[(g.pf - g.pa).abs() <= 8]
    recs.append(dict(team=t, wins=w, games=len(g), pd=(g.pf - g.pa).sum(), close_w=(close.pf > close.pa).sum(), close_l=(close.pf < close.pa).sum()))
R = pd.DataFrame(recs).set_index("team"); R["net_epa"] = opp_off - opp_def
R["win_rank"] = rk(R.wins / R.games); R["net_epa_rank"] = rk(R.net_epa); R["pd_rank"] = rk(R.pd)

print("=== NYJ ===")
print(R.loc[["NYJ"]].to_string())
print(orank("NYJ")); print(drank("NYJ"))
print(qb_weeks("NYJ").to_string()); print(qb_by_team("NYJ").to_string())
print(rb("B.Allen", "NYJ")); print(rb("B.Hall", "NYJ"))
nyj = pl[pl.posteam == "NYJ"]; print(f"  NYJ giveaways {int(nyj.interception.sum()+nyj.fumble_lost.sum())} (rank {rk(pl.groupby('posteam').apply(lambda x: x.interception.sum()+x.fumble_lost.sum()), True)['NYJ']}, 1 = fewest)")

print("\n=== PHI ===")
print(R.loc[["PHI"]].to_string()); print(orank("PHI")); print(drank("PHI"))
d = db[db.defteam == "PHI"]
print(f"  PHI D: explosive passes (20+) allowed/g {(d.yards_gained>=20).sum()/d.game_id.nunique():.1f} (rank {rk(db[db.yards_gained>=20].groupby('defteam').size()/db.groupby('defteam').game_id.nunique(), True)['PHI']}), "
      f"deep-pass EPA allowed rank {rk(db[db.air_yards>=20].groupby('defteam').epa.mean(), True)['PHI']}, short (<10 air) rank {rk(db[db.air_yards<10].groupby('defteam').epa.mean(), True)['PHI']}, "
      f"YAC allowed rank {rk(db[db.complete_pass==1].groupby('defteam').yards_after_catch.mean(), True)['PHI']}, 3rd-down conv allowed {pl[(pl.defteam=='PHI')&(pl.down==3)].third_down_converted.mean():.0%} (lg {pl[pl.down==3].third_down_converted.mean():.0%})")
print("  PHI D EPA by week:", pl[pl.defteam == "PHI"].groupby("week").epa.mean().round(2).to_dict())
loc = d.groupby("pass_location").epa.mean(); lgl = db.groupby("pass_location").epa.mean()
print("  PHI pass D by location:", loc.round(3).to_dict(), "lg:", lgl.round(3).to_dict())
for nm in ["Cooper DeJean", "Riq Woolen"]:
    ids = ids_of(nm); pdc = [c for c in p.columns if c.startswith("pass_defense") and c.endswith("player_id")]
    print(f"  {nm}: on record weeks {sorted(map(int, weeks_by_team(nm).keys()))}, passes defensed {int(p[pdc].isin(ids).any(axis=1).sum())}, INTs {int(p.interception_player_id.isin(ids).sum())}")
print(qb_weeks("PHI").to_string()); print(qb_by_team("PHI").to_string())
sb = runs[(runs.rusher_player_name == "S.Barkley")]
print(rb("S.Barkley", "PHI")); print("  Barkley by week:", sb.groupby("week").agg(n=("epa", "size"), epa=("epa", "mean"), ypc=("yards_gained", "mean")).round(2).to_dict("index"))
print(rec_table("PHI").to_string())

print("\n=== PIT ===")
print(R.loc[["PIT"]].to_string()); print(orank("PIT")); print(drank("PIT"))
print(qb_weeks("PIT").to_string()); print(qb_by_team("PIT").to_string())
qbs = qb_weeks("PIT"); rod = [c for c in qbs.columns if "Rodgers" in c]
if rod:
    last = qbs[qbs[rod[0]] > 0].index.max()
    for lbl, m in [(f"wk1-{last} (Rodgers)", pl.week <= last), (f"wk{last+1}+ (after)", pl.week > last)]:
        o = pl[(pl.posteam == "PIT") & m]; exp = o.defteam.map(opp_def).mean()
        g = team_games("PIT"); g = g[g.week <= last] if "Rodgers" in lbl else g[g.week > last]
        print(f"  PIT offense {lbl}: EPA/play {o.epa.mean():+.3f}, opp-adj {o.epa.mean()-exp:+.3f}, success {o.success.mean():.0%}, record {(g.pf>g.pa).sum()}-{(g.pf<g.pa).sum()}, pts/g {g.pf.mean():.1f}")
        def_split("PIT", m, lbl)
print(rec_table("PIT").to_string())
wr = tg[tg.pos == "WR"]
sdv = wr.groupby(["receiver_player_name", "game_id"]).epa.sum().groupby("receiver_player_name").agg(["std", "count"]).query("count>=8")
for n in ["D.Metcalf", "G.Bernard"]:
    x = tg[(tg.receiver_player_name == n)]
    if len(x):
        print(f"  {n}: by week", x.groupby("week").agg(t=("epa", "size"), epa=("epa", "sum"), yds=("receiving_yards", "sum")).round(1).to_dict("index"))
        if n in sdv.index: print(f"    game-to-game SD of total EPA {sdv.loc[n,'std']:.2f}, rank {int(sdv['std'].rank(ascending=False)[n])} of {len(sdv)} WRs (1 = most volatile)")
print(rb("J.Warren", "PIT")); print(rb("R.Dowdle", "PIT"))
# turnover margin
gm = pl.groupby(["game_id", "posteam"]).apply(lambda x: x.interception.sum() + x.fumble_lost.sum()).unstack()
allg = games[games.result.notna()].copy()
rows = []
for _, g in allg.iterrows():
    if g.game_id not in gm.index: continue
    h_to, a_to = gm.loc[g.game_id].get(g.home_team, 0), gm.loc[g.game_id].get(g.away_team, 0)
    for team, mine, theirs, margin in [(g.home_team, h_to, a_to, g.result), (g.away_team, a_to, h_to, -g.result)]:
        rows.append(dict(team=team, week=g.week, to_margin=theirs - mine, win=margin > 0, tie=margin == 0))
T = pd.DataFrame(rows)
T["bucket"] = np.sign(T.to_margin).map({1: "won TO battle", 0: "even", -1: "lost TO battle"})
lg = T.groupby("bucket").win.mean()
pt = T[T.team == "PIT"]
print("  PIT record by turnover margin:")
print(pt.groupby("bucket").agg(games=("win", "size"), wins=("win", "sum")).assign(league_win_pct=lg.round(2)).to_string())
print(f"  PIT takeaways/g {pl[pl.defteam=='PIT'].pipe(lambda x:(x.interception.sum()+x.fumble_lost.sum())/x.game_id.nunique()):.2f} (rank {rk(pl.groupby('defteam').apply(lambda x:(x.interception.sum()+x.fumble_lost.sum())/x.game_id.nunique()))['PIT']})")
