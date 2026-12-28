import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
pass_off = db.groupby("posteam").epa.mean(); poz = z(pass_off)
def d_vs_pass_offenses(team):
    d = db[db.defteam == team]; lgd = db
    strong = d[d.posteam.map(poz) > 0.5]; rest = d[d.posteam.map(poz) <= 0.5]
    ls = lgd[lgd.posteam.map(poz) > 0.5]; lr = lgd[lgd.posteam.map(poz) <= 0.5]
    # expected = what those offenses do on average
    return (f"{team} pass D vs strong pass offenses (z>0.5): {strong.epa.mean():+.3f} on {strong.game_id.nunique()} g {sorted(strong.posteam.unique())} "
            f"(those offenses' season avg {strong.posteam.map(pass_off).mean():+.3f}); vs rest {rest.epa.mean():+.3f} (their avg {rest.posteam.map(pass_off).mean():+.3f})")
print("=== SF ===")
net = opp_off - opp_def
print(f"SF net EPA rank {rk(net)['SF']}; top 5 net: {net.sort_values(ascending=False).head(5).round(3).to_dict()}")
print(orank("SF")); print(drank("SF")); print(team_games("SF").to_string(index=False))
print(d_vs_pass_offenses("SF"))
for t in ["SF"]:
    for n in [x for x in runs[runs.posteam == "SF"].rusher_player_name.value_counts().index[:3]]:
        r = runs[(runs.rusher_player_name == n) & (runs.posteam == "SF")]
        h1, h2 = r[r.week <= 6], r[r.week > 6]
        print(f"  {n}: {len(r)} runs EPA {r.epa.mean():+.3f} success {r.success.mean():.0%}; wk1-6 {h1.epa.mean():+.3f} ({len(h1)}), wk7+ {h2.epa.mean():+.3f} ({len(h2)}); "
              f"runs of 20+ {int((r.yards_gained>=20).sum())}, EPA without top-3 runs {r.epa.sort_values().iloc[:-3].mean():+.3f}")
sr = runs[runs.posteam == "SF"]
print(f"  SF rush EPA {sr.epa.mean():+.3f} rank {rk(runs.groupby('posteam').epa.mean())['SF']}; success {sr.success.mean():.0%} (lg {runs.success.mean():.0%}); stuffed {sr.stuff.mean():.0%} (lg {runs.stuff.mean():.0%})")
print(f"  league: does team rush EPA in wk1-6 predict wk7+? corr {runs[runs.week<=6].groupby('posteam').epa.mean().corr(runs[runs.week>6].groupby('posteam').epa.mean()):+.2f}")
print("  Mustapha weeks:", sorted(map(int, weeks_by_team("Malik Mustapha").keys())), " Sigle weeks:", sorted(map(int, weeks_by_team("Marques Sigle").keys())))
mw = sorted(weeks_by_team("Malik Mustapha").keys())
if mw:
    last = max(mw); def_split("SF", pl.week <= last, f"wk1-{last} (Mustapha)"); def_split("SF", pl.week > last, f"wk{last+1}+ (Sigle)")
print(qb_by_team("SF").to_string())

print("\n=== TB ===")
print(orank("TB")); print(drank("TB")); print(team_games("TB").to_string(index=False))
print(qb_by_team("TB").to_string()); qb_report("B.Mayfield")
print(rec_table("TB").to_string())
off = pl[pl.posteam == "TB"]
irv = off[(off.rusher_player_name == "B.Irving") | (off.receiver_player_name == "B.Irving")]
print(f"  Irving: {len(irv)/len(off):.0%} of TB plays, {irv.epa.mean():+.3f} EPA/play vs rest {off.drop(irv.index).epa.mean():+.3f}; {rb('B.Irving','TB')}")
print("  Irving weeks:", sorted(map(int, irv.week.unique())))
car = pl[(pl.defteam == "TB")]
print("  TB D EPA by week/opp:", car.groupby(["week", "posteam"]).epa.mean().round(2).to_dict())
to = pl.groupby("defteam").apply(lambda x: (x.interception.sum() + x.fumble_lost.sum()) / x.game_id.nunique())
print(f"  TB takeaways/g {to['TB']:.2f} rank {rk(to)['TB']}; run D rank {rk(runs.groupby('defteam').epa.mean(), True)['TB']}, stuff rate rank {rk(runs.groupby('defteam').stuff.mean())['TB']}")

print("\n=== WAS ===")
print(orank("WAS")); print(drank("WAS")); print(team_games("WAS").to_string(index=False))
d = pl[pl.defteam == "WAS"]
gd = d.groupby(["week", "posteam"]).agg(epa=("epa", "mean"), plays=("epa", "size")).reset_index()
gd["opp_off_rank"] = gd.posteam.map(rk(opp_off))
qbw = db.groupby(["game_id", "posteam"]).passer_player_name.agg(lambda s: s.value_counts().index[0])
gd["opp_qb"] = [qbw.get((g, t), "") for g, t in zip(d.groupby(["week", "posteam"]).game_id.first(), gd.posteam)]
gd["opp_qb_epa_rank"] = gd.opp_qb.map(rk(QB.groupby("passer_player_name").epa.mean()))
gd["wk_to"] = d.groupby(["week", "posteam"]).apply(lambda x: x.interception.sum() + x.fumble_lost.sum()).values
gd["pressure"] = db[db.defteam == "WAS"].groupby(["week", "posteam"]).pressure.mean().values
print(gd.round(3).to_string(index=False))
print(f"  corr(WAS D EPA, opp offense rank) {gd.epa.corr(gd.opp_off_rank):+.2f}; corr(WAS D EPA, WAS pressure) {gd.epa.corr(gd.pressure):+.2f}; corr(D EPA, takeaways) {gd.epa.corr(gd.wk_to):+.2f}")
lgsd = pl.groupby(["defteam", "game_id"]).epa.mean().groupby("defteam").std()
print(f"  WAS D game-to-game SD {lgsd['WAS']:.3f}, rank {rk(lgsd)['WAS']} (1 = most volatile), lg avg {lgsd.mean():.3f}")
print(qb_weeks("WAS").to_string()); print(qb_by_team("WAS").to_string())
cm = [n for n in runs[runs.posteam == "WAS"].rusher_player_name.unique() if "Croskey" in str(n)]
print("  ", rb(cm[0], "WAS") if cm else "no Croskey-Merritt", "| WAS rush rank", rk(runs.groupby('posteam').epa.mean())['WAS'])
