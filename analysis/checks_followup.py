import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
sc = pl[(pl.qb_scramble == 1)]
drop = pl[(pl["pass"] == 1) | (pl.qb_scramble == 1)]
for qb in ["J.Brissett", "B.Nix", "D.Prescott", "B.Young", "J.Goff", "C.Williams"]:
    s = sc[sc.rusher_player_name == qb]; n = (db.passer_player_name == qb).sum()
    dr = runs[(runs.rusher_player_name == qb)]  # designed QB runs
    print(f"{qb}: scrambles {len(s)} ({len(s)/(n+len(s)):.1%} of dropbacks), scramble EPA {s.epa.mean():+.3f}, designed runs {len(dr)} EPA {dr.epa.mean():+.3f}")
print(f"league scramble rate {pl.qb_scramble.sum()/len(drop):.1%}, scramble EPA {sc.epa.mean():+.3f}")
d = pl[pl.defteam == "DET"]
for lbl, w in [("wk1-6 (no Branch)", range(1, 7)), ("wk7-10 (Branch + Hutchinson)", range(7, 11)), ("wk11-12 (Branch + Joseph, no Hutchinson)", range(11, 13))]:
    def_split("DET", pl.week.isin(w), lbl)
print("def_epa z:", z(opp_def).round(2).sort_values().head(5).to_dict())
pa = db.groupby("posteam").pressure.mean()
print("pressure allowed z (high = leaky OL):", {t: round(v, 2) for t, v in z(pa).items() if t in ["MIA", "ATL", "SEA", "DAL", "CIN", "CLE"]})
print("def pressure z:", {t: round(v, 2) for t, v in z(db.groupby('defteam').pressure.mean()).items() if t in ["SEA", "ATL", "DEN", "DET", "CLE", "MIN"]})
deep = db[db.air_yards >= 20].groupby("defteam").epa.mean()
print("def deep EPA z (high = weak vs deep):", {t: round(v, 2) for t, v in z(deep).items() if t in ["ATL", "SEA", "MIA"]}, " deep-pass SD", round(deep.std(), 3))
