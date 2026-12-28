import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
pdz = z(db.groupby("defteam").epa.mean())
def opp_split(d, stat_z, cut=0.0, lab=("vs good Ds", "vs bad Ds")):
    good = d[d.defteam.map(stat_z) < cut]; bad = d[d.defteam.map(stat_z) >= cut]
    return f"{lab[0]} {good.epa.mean():+.3f} ({good.game_id.nunique()} g), {lab[1]} {bad.epa.mean():+.3f} ({bad.game_id.nunique()} g)"

print("=== HOU ===")
q = qb_report("C.Stroud")
w = q.groupby("week").agg(db=("epa", "size"), epa=("epa", "mean"), ints=("interception", "sum"), int_worthy=("is_interception_worthy", "sum"))
print(w.round(3).to_string())
lgw = QB.is_interception_worthy.sum(); lgi = QB.interception.sum()
print(f"  Stroud INTs {int(q.interception.sum())} vs INT-worthy {int(q.is_interception_worthy.sum())} (league converts {lgi/lgw:.0%} of INT-worthy to INTs); fumbles lost {int(q.fumble_lost.sum())}; cpoe {q.cpoe.mean():+.1f}")
print(f"  HOU off rank {rk(opp_off)['HOU']}, pass {rk(db.groupby('posteam').epa.mean())['HOU']}, rush {rk(runs.groupby('posteam').epa.mean())['HOU']}")
print(rec_table("HOU").to_string())
ht = tg[tg.posteam == "HOU"]; hg = team_games("HOU").set_index("week")
cg = ht.groupby("week").apply(lambda d: pd.Series({"collins_share": (d.receiver_player_name == "N.Collins").mean(), "collins_tgts": (d.receiver_player_name == "N.Collins").sum()}))
cg["pf"] = hg.pf; print(cg.round(2).to_string()); print(f"  corr(Collins targets, HOU points) {cg.collins_tgts.corr(cg.pf):+.2f}; corr(share, points) {cg.collins_share.corr(cg.pf):+.2f}")
print(team_games("HOU").to_string(index=False))
print(f"  HOU def rank {rk(opp_def, True)['HOU']}, pass {rk(db.groupby('defteam').epa.mean(), True)['HOU']}, run {rk(runs.groupby('defteam').epa.mean(), True)['HOU']}, pressure {rk(db.groupby('defteam').pressure.mean())['HOU']}")
nt = pl[(pl.interception != 1) & (pl.fumble_lost != 1)]
print(f"  HOU def excl. turnovers rank {rk(nt.groupby('defteam').epa.mean(), True)['HOU']}; takeaways {int(pl[pl.defteam=='HOU'].interception.sum()+pl[pl.defteam=='HOU'].fumble_lost.sum())}")
for nm in ["Azeez Al-Shaair", "Reed Blankenship", "Jalen Pitre"]:
    wk = sorted(map(int, weeks_by_team(nm).keys())); print(f"  {nm}: on record weeks {wk}")
aw = sorted(weeks_by_team("Azeez Al-Shaair").keys())
if aw:
    last = max(aw); def_split("HOU", pl.week <= last, f"wk1-{last} (with Al-Shaair)"); def_split("HOU", pl.week > last, f"after wk{last} (without)")

print("\n=== IND ===")
print(db[db.posteam == "IND"].groupby(["week", "passer_player_name"]).size().unstack(fill_value=0).to_string())
jt = runs[(runs.rusher_player_name == "J.Taylor") & (runs.posteam == "IND")]
ig = team_games("IND").set_index("week")
tw = jt.groupby("week").agg(runs=("epa", "size"), epa=("epa", "mean"), ypc=("yards_gained", "mean"), defteam=("defteam", "first"))
tw["opp_run_d_z"] = tw.defteam.map(z(runs.groupby("defteam").epa.mean())).round(2); tw["pf"] = ig.pf
offw = pl[pl.posteam == "IND"].groupby("week").epa.mean(); tw["ind_off_epa"] = offw
print(tw.round(3).to_string())
print(f"  Taylor EPA/run {jt.epa.mean():+.3f} (lg RB {runs.epa.mean():+.3f}); corr(Taylor EPA, IND points) {tw.epa.corr(tw.pf):+.2f}; corr(opp run D z, Taylor EPA) {tw.opp_run_d_z.corr(tw.epa):+.2f}")
print(f"  IND off rank {rk(opp_off)['IND']}, rush {rk(runs.groupby('posteam').epa.mean())['IND']}, pass {rk(db.groupby('posteam').epa.mean())['IND']}")
good = tw[tw.epa > 0]; bad = tw[tw.epa <= 0]
print(f"  IND points when Taylor EPA>0: {good.pf.mean():.1f} ({len(good)} g); when <=0: {bad.pf.mean():.1f} ({len(bad)} g)")

print("\n=== JAX ===")
q = qb_report("T.Lawrence")
print("  Lawrence " + opp_split(q, pdz, 0.0, ("vs above-avg pass Ds", "vs below-avg pass Ds")))
lgq = QB[QB.passer_player_name != "T.Lawrence"]
print("  league QBs " + opp_split(lgq, pdz, 0.0, ("vs above-avg pass Ds", "vs below-avg pass Ds")))
qg = q.groupby(["week", "defteam"]).agg(db=("epa", "size"), epa=("epa", "mean")).reset_index(); qg["opp_pass_d_z"] = qg.defteam.map(pdz).round(2)
print(qg.sort_values("opp_pass_d_z").round(3).to_string(index=False))
print(f"  JAX off rank {rk(opp_off)['JAX']}, pass {rk(db.groupby('posteam').epa.mean())['JAX']}, rush {rk(runs.groupby('posteam').epa.mean())['JAX']} (rush EPA {runs[runs.posteam=='JAX'].epa.mean():+.3f})")
print(rec_table("JAX").to_string())
print(team_games("JAX").to_string(index=False))
d = pl[pl.defteam == "JAX"]
print(f"  JAX def raw rank {rk(opp_def, True)['JAX']}; opponents' avg offense rank faced {d.groupby('game_id').posteam.first().map(rk(opp_off)).mean():.1f} (16.5 = average schedule)")
sos = pl.groupby("defteam").apply(lambda x: x.groupby("game_id").posteam.first().map(opp_off).mean())
adj = opp_def - sos
print(f"  JAX schedule of offenses faced rank (1 = toughest): {rk(sos)['JAX']}; opponent-adjusted D rank {rk(adj, True)['JAX']}")
print(f"  JAX def excl. turnovers rank {rk(nt.groupby('defteam').epa.mean(), True)['JAX']}; takeaways {int(d.interception.sum()+d.fumble_lost.sum())} (rank {rk(pl.groupby('defteam').apply(lambda x: x.interception.sum()+x.fumble_lost.sum()))['JAX']})")
bw = weeks_by_team("Jessie Bates"); print("  Bates by week:", {int(k): v for k, v in bw.items()})
first_jax = min([k for k, v in bw.items() if v == "JAX"], default=None)
if first_jax:
    def_split("JAX", pl.week < first_jax, f"wk1-{first_jax-1} (before Bates)"); def_split("JAX", pl.week >= first_jax, f"wk{first_jax}+ (with Bates)")
    def_split("ATL", pl.week < first_jax, "ATL before trade"); def_split("ATL", pl.week >= first_jax, "ATL after trade")
hid = ids_of("Travis Hunter")
pdc = [c for c in p.columns if c.startswith("pass_defense") and c.endswith("player_id")]
pbu = p[p[pdc].isin(hid).any(axis=1)]; ints = p[p.interception_player_id.isin(hid)] if "interception_player_id" in p else pd.DataFrame()
print(f"  Travis Hunter: passes defensed {len(pbu)}, INTs {len(ints)}; weeks on record {sorted(map(int, weeks_by_team('Travis Hunter').keys()))}; offensive targets {len(tg[tg.receiver_player_id.isin(hid)])}")
allpd = p.melt(value_vars=pdc, value_name="pid").pid.dropna().value_counts()
print(f"  passes-defensed rank among all players: {int((allpd > len(pbu)).sum()) + 1}")
