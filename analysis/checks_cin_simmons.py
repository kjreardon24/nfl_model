import os, numpy as np, pandas as pd
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
p = pd.read_parquet(os.path.join(D, "pbp_2026.parquet")); p = p[p.season_type == "REG"]
f = pd.read_parquet(os.path.join(D, "ftn_2026.parquet"))
p = p.merge(f[["nflverse_game_id", "nflverse_play_id", "is_contested_ball", "is_catchable_ball", "is_drop"]],
            left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "nflverse_play_id"], how="left")
pl = p[p.epa.notna() & ((p["pass"] == 1) | (p.rush == 1))].copy()
db = pl[pl["pass"] == 1].copy(); db["pressure"] = ((db.sack == 1) | (db.qb_hit == 1)).astype(int)
runs = pl[(pl.rush == 1) & (pl.qb_scramble != 1)].copy(); runs["stuff"] = (runs.yards_gained <= 0).astype(int)
rk = lambda s, asc=False: s.rank(ascending=asc).astype(int)

print("=== Simmons ===")
sid = "00-0035643"
cols = ["sack_player_id", "half_sack_1_player_id", "half_sack_2_player_id", "qb_hit_1_player_id", "qb_hit_2_player_id",
        "tackle_for_loss_1_player_id", "tackle_for_loss_2_player_id"]
cols = [c for c in cols if c in p.columns]
inv = p[p[cols].eq(sid).any(axis=1)]
wk = inv.groupby(["week", "defteam"]).agg(
    sacks=("sack_player_id", lambda s: (s == sid).sum()),
    qb_hits=("qb_hit_1_player_id", lambda s: (s == sid).sum()),
    tfl=("tackle_for_loss_1_player_id", lambda s: (s == sid).sum())).reset_index()
print(wk.to_string(index=False))
first_chi = wk[wk.defteam == "CHI"].week.min()
print(f"first CHI week with a Simmons splash play: {first_chi}")
# when did he first appear for CHI at all? use any player-id column
anyc = [c for c in p.columns if c.endswith("player_id")]
appear = p[p[anyc].eq(sid).any(axis=1)].groupby("defteam").week.agg(["min", "max", "nunique"])
print(appear)
d = pl[pl.defteam == "CHI"]
opp_off = pl.groupby("posteam").epa.mean()
for lbl, m in [("wk1-7 (pre-trade)", d.week < 8), ("wk8-12 (with Simmons)", d.week >= 8)]:
    x = d[m]; exp = x.posteam.map(opp_off).mean()
    dbx = x[x["pass"] == 1]
    print(f"CHI def {lbl}: EPA/play {x.epa.mean():+.3f} (opp-adj {x.epa.mean()-exp:+.3f}), pressure {((dbx.sack==1)|(dbx.qb_hit==1)).mean():.0%}, "
          f"run stuff {(x[(x.rush==1)].yards_gained<=0).mean():.0%}, {x.game_id.nunique()} games")

print("\n=== CIN ===")
cq = db[db.posteam == "CIN"].groupby(["week", "passer_player_name"]).size().unstack(fill_value=0); print(cq.to_string())
qbr = db.groupby("passer_player_name").filter(lambda z: len(z) > 150).groupby("passer_player_name").epa.mean()
b = db[db.passer_player_name == "J.Burrow"]
print(f"Burrow EPA/db {b.epa.mean():+.3f} rank {rk(qbr).get('J.Burrow')} of {len(qbr)}; cpoe {b.cpoe.mean():+.1f}; air yds/att {b.air_yards.mean():.1f}")
t = b[b.receiver_player_name.notna()]
byr = t.groupby("receiver_player_name").agg(tg=("epa", "size"), epa=("epa", "mean"), yac=("yards_after_catch", "mean")).query("tg>=15").sort_values("tg", ascending=False)
print(byr.round(3).to_string())
c = db[(db.posteam == "CIN") & db.receiver_player_name.notna()]
wkr = c.groupby(["week", "receiver_player_name"]).size().unstack(fill_value=0)
print(wkr[[x for x in ["J.Chase", "T.Higgins"] if x in wkr]].to_string())
last = c.week.max()
ch = db[(db.posteam == "CIN") & (db.week == last)]
cc = ch[ch.receiver_player_name == "J.Chase"]
print(f"\nWeek {last} vs {ch.defteam.iloc[0]}: CIN dropbacks {len(ch)}, CIN pass EPA {ch.epa.mean():+.3f}, sacks {int(ch.sack.sum())}, pressure {ch.pressure.mean():.0%}")
print(f"  Chase: {len(cc)} targets, {int(cc.complete_pass.sum())} catches, air yds/target {cc.air_yards.mean():.1f}, contested {cc.is_contested_ball.mean():.0%}, catchable {cc.is_catchable_ball.mean():.0%}, drops {int(cc.is_drop.sum())}")
print(cc[["qtr", "down", "ydstogo", "air_yards", "complete_pass", "is_contested_ball", "is_catchable_ball", "desc"]].to_string(index=False, max_colwidth=90))
print("  Chase targets/game season:", round(c[c.receiver_player_name == "J.Chase"].groupby("week").size().mean(), 1))
tgt_share = c.groupby("receiver_player_name").size().sort_values(ascending=False) / len(c)
print(" wk", last, "target distribution:", ch.receiver_player_name.value_counts().head(6).to_dict())
hig = set(c[c.receiver_player_name == "T.Higgins"].week)
cin = db[db.posteam == "CIN"]
print(f"CIN pass EPA with Higgins playing {cin[cin.week.isin(hig)].epa.mean():+.3f} ({len(hig)} g) vs without {cin[~cin.week.isin(hig)].epa.mean():+.3f} ({cin[~cin.week.isin(hig)].game_id.nunique()} g)")
chs = c[c.receiver_player_name == "J.Chase"]
for lbl, m in [("with Higgins", chs.week.isin(hig)), ("without", ~chs.week.isin(hig))]:
    x = chs[m]; print(f"  Chase {lbl}: {len(x)/max(x.week.nunique(),1):.1f} tgt/g, EPA/tgt {x.epa.mean():+.3f}")
pa = db.groupby("posteam").pressure.mean(); st = runs.groupby("posteam").stuff.mean(); sk = db.groupby("posteam").sack.mean()
print(f"CIN OL: pressure allowed rank {rk(pa, True)['CIN']}, sack rate rank {rk(sk, True)['CIN']}, runs stuffed rank {rk(st, True)['CIN']}, rush EPA rank {rk(runs.groupby('posteam').epa.mean())['CIN']}")
dd = pl.groupby("defteam").epa.mean()
print(f"CIN def EPA rank {rk(dd, True)['CIN']}, pass D {rk(db.groupby('defteam').epa.mean(), True)['CIN']}, run D {rk(runs.groupby('defteam').epa.mean(), True)['CIN']}")
print(f"CIN off EPA rank {rk(pl.groupby('posteam').epa.mean())['CIN']}, pass {rk(db.groupby('posteam').epa.mean())['CIN']}")
rd = runs.groupby("defteam").epa.mean(); print("MIN run D rank:", rk(rd, True)["MIN"], " MIN pressure rank:", rk(db.groupby('defteam').pressure.mean())["MIN"])
