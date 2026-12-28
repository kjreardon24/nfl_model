import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
nt = pl[(pl.interception != 1) & (pl.fumble_lost != 1)]
sos = pl.groupby("defteam").apply(lambda x: x.groupby("game_id").posteam.first().map(opp_off).mean())
def drank(t):
    return (f"{t} D: EPA rank {rk(opp_def, True)[t]}, opp-adj {rk(opp_def - sos, True)[t]}, excl TO {rk(nt.groupby('defteam').epa.mean(), True)[t]}, "
            f"pass {rk(db.groupby('defteam').epa.mean(), True)[t]}, run {rk(runs.groupby('defteam').epa.mean(), True)[t]}, pressure {rk(db.groupby('defteam').pressure.mean())[t]}")
def orank(t):
    return f"{t} O: EPA rank {rk(opp_off)[t]}, pass {rk(db.groupby('posteam').epa.mean())[t]}, rush {rk(runs.groupby('posteam').epa.mean())[t]}"
def pergame(name):
    q = db[db.passer_player_name == name]
    return q.groupby(["week", "defteam"]).agg(db=("epa", "size"), epa=("epa", "mean"), cpoe=("cpoe", "mean"), sacks=("sack", "sum"), ints=("interception", "sum"), tds=("pass_touchdown", "sum")).round(3)

print("=== ATL ==="); print(orank("ATL")); print(drank("ATL"))
off = pl[pl.posteam == "ATL"]
lb = off[(off.receiver_player_name == "D.London") | (off.rusher_player_name == "B.Robinson") | (off.receiver_player_name == "B.Robinson")]
print(f"  London + Bijan: {len(lb)/len(off):.0%} of ATL plays, {lb.epa.sum():+.1f} total EPA vs rest of offense {off.epa.sum()-lb.epa.sum():+.1f}")
print(rec_table("ATL").to_string())
b = runs[runs.rusher_player_name == "B.Robinson"]; print(f"  Bijan rushing EPA {b.epa.mean():+.3f} on {len(b)} (lg RB {runs.epa.mean():+.3f})")
print(pergame("A.Dalton").to_string())
print(team_games("ATL").to_string(index=False))

print("\n=== NE ==="); print(orank("NE")); print(drank("NE"))
print(pergame("T.DeVito").to_string())
print(pergame("D.Maye").tail(3).to_string())
jid = ids_of("Gabe Jacas"); print("Jacas ids", list(jid), roster[roster.full_name == "Gabe Jacas"].position.tolist())
nd = db[db.defteam == "NE"].copy(); nd["gj"] = nd[PRESS_COLS].isin(jid).any(axis=1)
pl_all = pd.concat([db[c] for c in PRESS_COLS]).dropna().value_counts()
print(f"  Jacas sacks+QB hits: {int(nd.gj.sum())}, rank among all players {int((pl_all > nd.gj.sum()).sum())+1}; NE team pressure rank {rk(db.groupby('defteam').pressure.mean())['NE']}")
w = db[db.defteam == "NE"].groupby("week").epa.mean()
print("  NE pass D EPA by week:", w.round(2).to_dict())
print(rec_table("NE").to_string())
tes = tg[tg.pos == "TE"].groupby("receiver_player_name").agg(t=("epa", "size"), epa=("epa", "mean")).query("t>=25")
for n in ["H.Henry", "J.Raridon"]:
    print(f"  {n}: TE EPA rank {rk(tes.epa).get(n, '-')} of {len(tes)} (25+ tgts)")

print("\n=== NO ==="); print(orank("NO")); print(drank("NO"))
print(pergame("S.Rattler").to_string())
o = tg[(tg.receiver_player_name == "C.Olave")]
ow = o.groupby("week").agg(tgts=("epa", "size"), epa_tgt=("epa", "mean"), yds=("receiving_yards", "sum"), catchable=("is_catchable_ball", "mean"))
print(ow.round(2).to_string())
for lbl, m in [("wk1-6", o.week <= 6), ("wk7-13", o.week >= 7)]:
    x = o[m]; print(f"  Olave {lbl}: {len(x)/x.week.nunique():.1f} tgt/g, EPA/tgt {x.epa.mean():+.3f}, yds/g {x.receiving_yards.sum()/x.week.nunique():.0f}")
sh = db[(db.posteam == "NO")]
print(f"  NO pass EPA wk1-6 {sh[sh.week<=6].epa.mean():+.3f}, wk7-12 {sh[(sh.week>=7)&(sh.week<=12)].epa.mean():+.3f}")

print("\n=== NYG ==="); print(orank("NYG")); print(drank("NYG"))
print(rec_table("NYG").to_string())
nt_ = tg[tg.posteam == "NYG"]; ng = team_games("NYG").set_index("week")
x = nt_.groupby("week").apply(lambda d: pd.Series({"nabers_tgts": (d.receiver_player_name == "M.Nabers").sum(), "share": (d.receiver_player_name == "M.Nabers").mean()}))
x["pf"] = ng.pf; print(x.round(2).to_string()); print(f"  corr(Nabers targets, NYG points) {x.nabers_tgts.corr(x.pf):+.2f}, corr(share, points) {x.share.corr(x.pf):+.2f}")
nb = nt_[nt_.receiver_player_name == "M.Nabers"]
print(f"  Nabers with McCarthy: {len(nb[nb.passer_player_name=='J.McCarthy'])} tgts, EPA/tgt {nb[nb.passer_player_name=='J.McCarthy'].epa.mean():+.3f}; with Winston {nb[nb.passer_player_name=='J.Winston'].epa.mean():+.3f}")
for n in ["C.Skattebo", "D.Singletary"]:
    r = runs[runs.rusher_player_name == n]; print(f"  {n}: {len(r)} runs EPA {r.epa.mean():+.3f} success {r.success.mean():.0%}, YPC {r.yards_gained.mean():.1f}")
cw = weeks_by_team("Abdul Carter"); allw = sorted(pl[pl.defteam == "NYG"].week.unique())
cid = ids_of("Abdul Carter")
gd = db[db.defteam == "NYG"].copy(); gd["ac"] = gd[PRESS_COLS].isin(cid).any(axis=1)
print(f"  Carter on record weeks {sorted(map(int, cw))}; NYG games {list(map(int, allw))}; Carter sacks+hits {int(gd.ac.sum())}")
pa_ = db.groupby("posteam").pressure.mean()
for lbl, m in [("with Carter", gd.week.isin(cw)), ("without", ~gd.week.isin(cw))]:
    y = gd[m]
    if len(y): print(f"  NYG pressure {lbl}: {y.pressure.mean():.1%} on {len(y)} db ({y.week.nunique()} g); those opponents usually allow {y.posteam.map(pa_).mean():.1%}; pass D EPA {y.epa.mean():+.3f}")
li = tg[tg.receiver_player_name == "I.Likely"]
tes = tg[tg.pos == "TE"].groupby("receiver_player_name").agg(t=("epa", "size"), epa=("epa", "mean"), yds=("receiving_yards", "sum"), g=("game_id", "nunique")).query("t>=25")
tes["ypg"] = tes.yds / tes.g
print(f"  Likely: {len(li)} tgts, EPA/tgt {li.epa.mean():+.3f}; TE rank by EPA {rk(tes.epa).get('I.Likely')} / by yds per game {rk(tes.ypg).get('I.Likely')} of {len(tes)}")
