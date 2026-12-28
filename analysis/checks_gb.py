import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
print("=== GB ===")
pa = db.groupby("posteam").pressure.mean(); st = runs.groupby("posteam").stuff.mean()
print(f"OL: pressure allowed rank {rk(pa, True)['GB']} of 32, runs stuffed rank {rk(st, True)['GB']}, sack rate rank {rk(db.groupby('posteam').sack.mean(), True)['GB']}")
qb_report("J.Love")
print(f"GB off rank {rk(opp_off)['GB']}, pass {rk(db.groupby('posteam').epa.mean())['GB']}, rush {rk(runs.groupby('posteam').epa.mean())['GB']}")
gr = runs[runs.posteam == "GB"]
print(gr.groupby("rusher_player_name").agg(runs=("epa", "size"), epa=("epa", "mean"), ypc=("yards_gained", "mean"), stuffed=("stuff", "mean"),
      weeks=("week", lambda w: sorted(set(map(int, w))))).query("runs>=10").round(3).to_string())
print(f"  league RB EPA/run {runs.epa.mean():+.3f}")
pd_ = db.groupby("defteam").epa.mean(); pct = pd_.rank(pct=True, ascending=True)   # low pct = best pass D
gp = db[db.posteam == "GB"].assign(opp_pct=lambda d: d.defteam.map(pct))
top = gp[gp.opp_pct <= 0.15]; rest = gp[gp.opp_pct > 0.15]
print(f"GB pass vs top-15% pass Ds: {top.epa.mean():+.3f} ({top.game_id.nunique()} g: {sorted(top.defteam.unique())}); vs rest {rest.epa.mean():+.3f} ({rest.game_id.nunique()} g)")
print(rec_table("GB").to_string())
for nm in ["M.Golden", "C.Watson"]:
    x = tg[(tg.receiver_player_name == nm) & (tg.posteam == "GB")]; print(f"  {nm} weeks with targets: {sorted(map(int, x.week.unique()))}")
print(f"GB def rank {rk(opp_def, True)['GB']}, pass D rank {rk(pd_, True)['GB']}, deep-pass D rank {rk(db[db.air_yards>=20].groupby('defteam').epa.mean(), True)['GB']}")

print("\n--- Micah Parsons ---")
mid = ids_of("Micah Parsons"); print("ids", mid, "team", roster[roster.full_name == "Micah Parsons"].team.unique())
gd = db[db.defteam == "GB"].copy()
gd["mp"] = gd[PRESS_COLS].isin(mid).any(axis=1).astype(int)
played = set(p[p[[c for c in p.columns if c.endswith('player_id')]].isin(mid).any(axis=1)].game_id)
gd = gd[gd.game_id.isin(played)]
print(f"games with Parsons on record: {len(played)}; GB dropbacks faced {len(gd)}; Parsons sacks+QB hits {gd.mp.sum()} ({gd.mp.mean():.1%} of dropbacks); GB team pressure {gd.pressure.mean():.1%}")
pa_z = z(pa)
gd["opp_ol"] = pd.cut(gd.posteam.map(pa_z), [-9, -0.43, 0.43, 9], labels=["strong OL (top third)", "average OL", "weak OL (bottom third)"])
print(gd.groupby("opp_ol", observed=True).agg(dropbacks=("mp", "size"), parsons_rate=("mp", "mean"), team_rate=("pressure", "mean"),
      opps=("posteam", lambda s: sorted(s.unique()))).to_string(float_format=lambda v: f"{v:.1%}"))
gd["gb_state"] = pd.cut(gd.score_differential, [-99, -8.5, -0.5, 0.5, 8.5, 99],
                        labels=["GB up 9+", "GB up 1-8", "tied", "GB down 1-8", "GB down 9+"])
print(gd.groupby("gb_state", observed=True).agg(dropbacks=("mp", "size"), parsons_rate=("mp", "mean"), team_rate=("pressure", "mean")).to_string(float_format=lambda v: f"{v:.1%}"))
lg = db.assign(st=pd.cut(db.score_differential, [-99, -8.5, -0.5, 0.5, 8.5, 99], labels=["def up 9+", "def up 1-8", "tied", "def down 1-8", "def down 9+"]))
print("  league pressure rate by defense game state:", lg.groupby("st", observed=True).pressure.mean().round(3).to_dict())
print(gd.groupby(["week", "posteam"]).agg(db=("mp", "size"), parsons=("mp", "sum")).assign(opp_ol_z=lambda d: [round(pa_z[t], 2) for _, t in d.index]).to_string())
