import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
print("=== SEA ===")
sr = runs[runs.posteam == "SEA"]
print(sr.groupby("rusher_player_name").agg(runs=("epa", "size"), epa=("epa", "mean"), ypc=("yards_gained", "mean"), success=("success", "mean"),
      weeks=("week", lambda w: f"{w.min()}-{w.max()} ({w.nunique()} g)")).query("runs>=10").round(3).to_string())
rr = runs.groupby("posteam").epa.mean()
print(f"SEA rush EPA {sr.epa.mean():+.3f}, rank {rk(rr)['SEA']}; league avg team {rr.mean():+.3f}, SD {rr.std():.3f}; SEA runs/g {len(sr)/sr.game_id.nunique():.0f}")
pw = sorted(map(int, weeks_by_team("Jadarian Price").keys())); print("Price weeks on record:", pw)
print("SEA carries share by week:"); print(sr.groupby(["week", "rusher_player_name"]).size().unstack(fill_value=0).loc[:, lambda d: d.sum() >= 10].to_string())
q = qb_report("S.Darnold")
print(f"  Darnold sack% when pressured {q[q.pressure==1].sack.mean():.0%} (lg {QB[QB.pressure==1].sack.mean():.0%}); INT-worthy pressured {q[q.pressure==1].is_interception_worthy.mean():.1%} (lg {QB[QB.pressure==1].is_interception_worthy.mean():.1%})")
gap = lambda d: d[d.pressure == 0].epa.mean() - d[d.pressure == 1].epa.mean()
gaps = QB.groupby("passer_player_name").apply(gap)
print(f"  clean-minus-pressured gap: Darnold {gap(q):.3f}, rank {rk(gaps)['S.Darnold']} of {len(gaps)} (1 = biggest drop-off)")
print(rec_table("SEA").to_string())
d = pl[pl.defteam == "SEA"]
to = pl.groupby("defteam").apply(lambda x: (x.interception.sum() + x.fumble_lost.sum()) / x.game_id.nunique())
nt = pl[(pl.interception != 1) & (pl.fumble_lost != 1)]
iw = db.groupby("defteam").is_interception_worthy.sum(); ints = db.groupby("defteam").interception.sum()
fum = pl.groupby("defteam").fumble.sum(); fl = pl.groupby("defteam").fumble_lost.sum()
print(f"SEA def EPA rank {rk(opp_def, True)['SEA']}, excluding turnovers rank {rk(nt.groupby('defteam').epa.mean(), True)['SEA']}; pass D {rk(db.groupby('defteam').epa.mean(), True)['SEA']}, run D {rk(runs.groupby('defteam').epa.mean(), True)['SEA']}")
print(f"  takeaways/g SEA {to['SEA']:.2f} (rank {rk(to)['SEA']}), league {to.mean():.2f}")
print(f"  SEA INTs {int(ints['SEA'])} on {int(iw['SEA'])} INT-worthy throws by opponents ({ints['SEA']/iw['SEA']:.0%}; league {ints.sum()/iw.sum():.0%})")
print(f"  SEA fumbles forced {int(fum['SEA'])}, recovered {int(fl['SEA'])} ({fl['SEA']/fum['SEA']:.0%}; league {fl.sum()/fum.sum():.0%})")
ex_int = iw['SEA'] * ints.sum() / iw.sum(); ex_fl = fum['SEA'] * fl.sum() / fum.sum()
g = d.game_id.nunique()
print(f"  expected takeaways at league luck: {ex_int + ex_fl:.1f} vs actual {int(ints['SEA'] + fl['SEA'])} over {g} g -> {(ex_int + ex_fl - ints['SEA'] - fl['SEA'])/g:+.2f}/g")
print(f"  pressure rank {rk(db.groupby('defteam').pressure.mean())['SEA']}")
