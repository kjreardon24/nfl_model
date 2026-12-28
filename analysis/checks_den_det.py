import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
print("=== DEN ===")
q = qb_report("B.Nix")
deep = lambda d: d[d.air_yards >= 20]
print(f"  Nix deep (20+ air): {len(deep(q))} att, EPA {deep(q).epa.mean():+.3f} (lg {deep(QB).epa.mean():+.3f}); scrambles {int(q.qb_scramble.sum())} ({q.qb_scramble.mean():.1%} vs lg {QB.qb_scramble.mean():.1%})")
nr = runs[runs.passer_player_name.isna() & (runs.rusher_player_name == "B.Nix")]
q4 = q[(q.qtr >= 4) & (q.score_differential.between(-8, 0))]; l4 = QB[(QB.qtr >= 4) & (QB.score_differential.between(-8, 0))]
print(f"  Nix 4th qtr/OT trailing by 0-8: {len(q4)} db, EPA {q4.epa.mean():+.3f} (lg {l4.epa.mean():+.3f})")
for qb in ["D.Prescott", "J.Goff", "B.Young"]:
    x = db[db.passer_player_name == qb]
print(team_games("DEN").to_string(index=False))
rd = runs.groupby("defteam").epa.mean(); rdz = z(rd)
for rb in ["J.Coleman", "R.Harvey"]:
    r = runs[(runs.rusher_player_name == rb) & (runs.posteam == "DEN")]
    if r.empty: print(rb, "no runs"); continue
    g = r.groupby(["week", "defteam"]).agg(n=("epa", "size"), epa=("epa", "mean"), ypc=("yards_gained", "mean")).reset_index()
    g["opp_run_def_pct"] = g.defteam.map(rd.rank(pct=True, ascending=False)).round(2)  # 1.0 = best run D
    print(f"{rb}: {len(r)} runs, EPA {r.epa.mean():+.3f}, success {r.success.mean():.0%} (lg RB EPA {runs.epa.mean():+.3f}); weeks {sorted(r.week.unique())}")
    if rb == "J.Coleman":
        print(g.sort_values("opp_run_def_pct").round(2).to_string(index=False))
        top = g[g.opp_run_def_pct > 0.6]; rest = g[g.opp_run_def_pct <= 0.6]
        print(f"  vs top-40% run D: {np.average(top.epa, weights=top.n):+.3f} ({top.n.sum()} runs); vs rest {np.average(rest.epa, weights=rest.n):+.3f} ({rest.n.sum()} runs)")
    rt = tg[(tg.receiver_player_name == rb) & (tg.posteam == "DEN")]
    print(f"  {rb} receiving: {len(rt)} tgts in {rt.week.nunique()} g, EPA/tgt {rt.epa.mean():+.3f}")
print(rec_table("DEN").to_string())
dt = tg[tg.posteam == "DEN"]
pg = pl[pl.posteam == "DEN"].groupby("game_id").agg(week=("week", "first"))
pg["bryant_engram_tgts"] = dt[dt.receiver_player_name.isin(["P.Bryant", "E.Engram"])].groupby("game_id").size()
pg = pg.fillna(0); pts = team_games("DEN").set_index("week").pf
pg["pf"] = pg.week.map(pts)
print(f"  corr(Bryant+Engram targets, DEN points) = {pg.bryant_engram_tgts.corr(pg.pf):+.2f}")
for nm in ["C.Sutton", "J.Waddle"]:
    x = dt[dt.receiver_player_name == nm]
    if len(x): print(f"  {nm}: catchable-ball catch rate {x[x.is_catchable_ball==True].complete_pass.mean():.0%} (lg WR {tg[(tg.pos=='WR')&(tg.is_catchable_ball==True)].complete_pass.mean():.0%}), drops {int(x.is_drop.sum())}")
print(f"  DEN def rank {rk(opp_def, True)['DEN']}, pressure rank {rk(db.groupby('defteam').pressure.mean())['DEN']}; games allowing 30+: {(team_games('DEN').pa>=30).sum()}/{len(team_games('DEN'))}")
dd = db[db.defteam == "DEN"]
pa = db.groupby("posteam").pressure.mean()
g = dd.groupby("posteam").pressure.mean().to_frame("den_press"); g["opp_allowed"] = g.index.map(pa)
print(f"  DEN pressure vs opponents' usual pressure allowed: DEN gets {g.den_press.mean():.0%} vs opps usually allow {g.opp_allowed.mean():.0%}; corr {g.den_press.corr(g.opp_allowed):+.2f}")
for nm in ["Nik Bonitto", "Jonathon Cooper"]:
    ids = roster[roster.full_name == nm].gsis_id.unique()
    cols = [c for c in ["sack_player_id", "half_sack_1_player_id", "half_sack_2_player_id", "qb_hit_1_player_id", "qb_hit_2_player_id"] if c in p]
    print(f"  {nm}: plays with sack/QB hit {int(p[cols].isin(ids).any(axis=1).sum())}")

print("\n=== DET ===")
q = qb_report("J.Goff")
jw = tg[(tg.receiver_player_name == "J.Williams") & (tg.posteam == "DET")]
for lbl, m in [("deep 20+ air", jw.air_yards >= 20), ("middle 10-19 (crossers proxy)", (jw.air_yards.between(10, 19)) & (jw.pass_location == "middle")),
               ("other", ~((jw.air_yards >= 20) | ((jw.air_yards.between(10, 19)) & (jw.pass_location == "middle"))))]:
    x = jw[m]; print(f"  J.Williams {lbl}: {len(x)} tgts, EPA/tgt {x.epa.mean():+.3f}")
print(f"  league WR deep EPA/tgt {tg[(tg.pos=='WR')&(tg.air_yards>=20)].epa.mean():+.3f}, other {tg[(tg.pos=='WR')&(tg.air_yards<20)].epa.mean():+.3f}")
print(team_games("DET").to_string(index=False))
for nm in ["Brian Branch", "Kerby Joseph", "Aidan Hutchinson"]:
    w, _ = player_weeks(nm); print(f"  {nm} appears in pbp weeks: {list(map(int, w))}")
