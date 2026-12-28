import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
pdz = z(db.groupby("defteam").epa.mean())
print("=== LV ===")
print(db[db.posteam == "LV"].groupby(["week", "passer_player_name"]).size().unstack(fill_value=0).to_string())
qb = [n for n in db[db.posteam == "LV"].passer_player_name.unique() if "Mendoza" in str(n)]
q = qb_report(qb[0]) if qb else None
mw = sorted(q.week.unique()) if q is not None else []
lvd = db[(db.posteam == "LV")]
pa = db.groupby(["posteam"]).pressure.mean()
print(f"  LV pressure allowed in Mendoza games {lvd[lvd.week.isin(mw)].pressure.mean():.1%} (lg {db.pressure.mean():.1%}); LV season rank {rk(pa, True)['LV']}")
t = tg[tg.posteam == "LV"]; lgw = tg[tg.pos.isin(["WR", "TE"])]
print(f"  'getting open' proxies, LV WR/TE targets: contested {t[t.pos.isin(['WR','TE'])].is_contested_ball.mean() if 'is_contested_ball' in t else float('nan')}")
print(rec_table("LV").to_string())
for nm in ["Brock Bowers"]:
    print(f"  {nm} weeks on record: {sorted(map(int, weeks_by_team(nm).keys()))}")
j = runs[(runs.rusher_player_name == "A.Jeanty")].copy()
j["zone"] = np.where(j.run_gap == "end", "outside (end)", np.where(j.run_location == "middle", "middle", "inside (guard/tackle)"))
lg = runs.assign(zone=np.where(runs.run_gap == "end", "outside (end)", np.where(runs.run_location == "middle", "middle", "inside (guard/tackle)")))
out = j.groupby("zone").agg(runs=("epa", "size"), epa=("epa", "mean"), ypc=("yards_gained", "mean"), success=("success", "mean"))
out["league_epa"] = lg.groupby("zone").epa.mean()
print(f"Jeanty rushing: {len(j)} runs, EPA {j.epa.mean():+.3f}"); print(out.round(3).to_string())
jr = tg[tg.receiver_player_name == "A.Jeanty"]; rbs = tg[tg.pos == "RB"]
print(f"  Jeanty receiving: {len(jr)} tgts, EPA/tgt {jr.epa.mean():+.3f} (lg RB {rbs.epa.mean():+.3f}), YAC {jr.yards_after_catch.mean():.1f}, rank among RBs w/25+ tgts "
      f"{rk(rbs.groupby('receiver_player_name').epa.agg(['mean','size']).query('size>=25')['mean']).get('A.Jeanty')} of {len(rbs.groupby('receiver_player_name').size().loc[lambda s: s>=25])}")

print("\n=== MIA ===")
print(db[db.posteam == "MIA"].groupby(["week", "passer_player_name"]).size().unstack(fill_value=0).to_string())
for n in db[db.posteam == "MIA"].passer_player_name.value_counts().index[:3]:
    qb_report(n)
print(f"  MIA off rank {rk(opp_off)['MIA']}, pass {rk(db.groupby('posteam').epa.mean())['MIA']}, rush {rk(runs.groupby('posteam').epa.mean())['MIA']}")
g = runs[(runs.posteam == "MIA")].groupby("rusher_player_name").agg(runs=("epa", "size"), epa=("epa", "mean"), ypc=("yards_gained", "mean")).query("runs>=15")
print(g.round(3).to_string())
print(rec_table("MIA").to_string())
gordon = [n for n in pl[pl.posteam == "MIA"].rusher_player_name.dropna().unique() if "Gordon" in n]
print("  Gordon name:", gordon)
if gordon:
    gn = gordon[0]
    touches = pl[(pl.posteam == "MIA") & ((pl.rusher_player_name == gn) | ((pl.receiver_player_name == gn) & (pl.complete_pass == 1)))].groupby("week").size()
    mg = team_games("MIA").set_index("week"); mg["gordon_touches"] = touches; mg = mg.fillna({"gordon_touches": 0})
    print(mg[["opp", "pf", "pa", "gordon_touches"]].to_string()); print(f"  corr(Gordon touches, MIA points) {mg.gordon_touches.corr(mg.pf):+.2f} (note: leading teams run more, so this partly reverses cause and effect)")
    gt = pl[(pl.posteam == "MIA") & (pl.rusher_player_name == gn)]
    h1 = gt[gt.qtr <= 2].groupby("week").size(); mg["gordon_1H_runs"] = h1; mg = mg.fillna({"gordon_1H_runs": 0})
    print(f"  corr(Gordon FIRST-HALF carries, MIA points) {mg.gordon_1H_runs.corr(mg.pf):+.2f}")
dn = [n for n in tg[tg.posteam == "MIA"].receiver_player_name.unique() if "Douglas" in str(n)]; print("  Douglas:", dn)
tg_mia = team_games("MIA"); w = (tg_mia.pf > tg_mia.pa).sum()
d = pl[pl.defteam == "MIA"]; sos = pl.groupby("defteam").apply(lambda x: x.groupby("game_id").posteam.first().map(opp_off).mean())
print(f"  MIA record {w}-{len(tg_mia)-w}; points allowed/g {tg_mia.pa.mean():.1f}; D EPA rank {rk(opp_def, True)['MIA']}, opp-adj rank {rk(opp_def - sos, True)['MIA']}, "
      f"excl turnovers {rk(pl[(pl.interception!=1)&(pl.fumble_lost!=1)].groupby('defteam').epa.mean(), True)['MIA']}; plays faced/g {len(d)/d.game_id.nunique():.0f} (lg {len(pl)/pl.game_id.nunique()/2:.0f})")
ms = pl[pl.posteam == "MIA"]; print(f"  MIA offense giveaways {int(ms.interception.sum()+ms.fumble_lost.sum())}, avg starting field position for opponents not computed")

print("\n=== MIN ===")
print(db[db.posteam == "MIN"].groupby(["week", "passer_player_name"]).size().unstack(fill_value=0).to_string())
q = qb_report("K.Cousins")
pct = db.groupby("defteam").epa.mean().rank(pct=True)  # low = good D
top = q[q.defteam.map(pct) <= 0.30]; rest = q[q.defteam.map(pct) > 0.30]
lt = QB[QB.defteam.map(pct) <= 0.30]; lr = QB[QB.defteam.map(pct) > 0.30]
print(f"  Cousins vs top-30% pass Ds {top.epa.mean():+.3f} ({top.game_id.nunique()} g: {sorted(top.defteam.unique())}), vs rest {rest.epa.mean():+.3f} ({rest.game_id.nunique()} g); league QBs {lt.epa.mean():+.3f} / {lr.epa.mean():+.3f}")
print(rec_table("MIN").to_string())
tes = tg[tg.pos == "TE"].groupby("receiver_player_name").agg(t=("epa", "size"), epa=("epa", "mean"), yds=("receiving_yards", "sum")).query("t>=30")
print(f"  Hockenson among {len(tes)} TEs (30+ tgts): EPA rank {rk(tes.epa).get('T.Hockenson')}, yards rank {rk(tes.yds).get('T.Hockenson')}")
