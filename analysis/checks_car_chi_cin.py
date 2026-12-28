import os, numpy as np, pandas as pd
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
p = pd.read_parquet(os.path.join(D, "pbp_2026.parquet")); p = p[p.season_type == "REG"]
f = pd.read_parquet(os.path.join(D, "ftn_2026.parquet"))
p = p.merge(f[["nflverse_game_id", "nflverse_play_id", "is_qb_out_of_pocket", "is_interception_worthy", "is_drop",
               "is_catchable_ball", "is_contested_ball", "n_pass_rushers", "n_blitzers"]],
            left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "nflverse_play_id"], how="left")
pos = pd.read_csv(os.path.join(D, "roster_2026.csv")).drop_duplicates("gsis_id").set_index("gsis_id").position
pl = p[p.epa.notna() & ((p["pass"] == 1) | (p.rush == 1))].copy()
db = pl[pl["pass"] == 1].copy(); db["pressure"] = ((db.sack == 1) | (db.qb_hit == 1)).astype(int)
runs = pl[(pl.rush == 1) & (pl.qb_scramble != 1)].copy(); runs["stuff"] = (runs.yards_gained <= 0).astype(int)
rk = lambda s, asc=False: s.rank(ascending=asc).astype(int)
g = pd.read_csv(os.path.join(D, "games.csv")); g = g[(g.season == 2026) & (g.game_type == "REG")]

print("=== CAR ===")
c = g[((g.home_team == "CAR") | (g.away_team == "CAR")) & g.result.notna()][["week", "weekday", "away_team", "home_team", "away_score", "home_score"]]
print(c.to_string(index=False))
off = pl[pl.posteam == "CAR"].groupby("week").agg(defteam=("defteam", "first"), epa=("epa", "mean"), success=("success", "mean"),
      turnovers_forced_by_opp=("interception", "sum"))
off["opp_def_rank"] = off.defteam.map(rk(pl.groupby("defteam").epa.mean(), True))
print(off.round(3).to_string())
mnf = c[c.weekday == "Monday"].week.max()
x = pl[(pl.posteam == "CAR") & (pl.week == mnf)]
print(f"MNF wk{mnf}: plays {len(x)}, EPA/play {x.epa.mean():+.3f}, success {x.success.mean():.0%}, explosive(20+ yds) {(x.yards_gained>=20).sum()}, "
      f"EPA without top-3 plays {x.epa.sort_values().iloc[:-3].mean():+.3f}; CAR season off EPA {pl[pl.posteam=='CAR'].epa.mean():+.3f} (rank {rk(pl.groupby('posteam').epa.mean())['CAR']})")
tb = pl[pl.defteam == "TB"]
print(f"TB def EPA/play {tb.epa.mean():+.3f} rank {rk(pl.groupby('defteam').epa.mean(), True)['TB']}; TB def before wk{mnf}: {tb[tb.week<mnf].epa.mean():+.3f}")
print(f"CAR off: pass rank {rk(db.groupby('posteam').epa.mean())['CAR']}, rush rank {rk(runs.groupby('posteam').epa.mean())['CAR']}")
h = runs[runs.rusher_player_name == "C.Hubbard"]
rd = runs.groupby("defteam").epa.mean(); rdz = (rd - rd.mean()) / rd.std()
hg = h.groupby(["week", "defteam"]).agg(n=("epa", "size"), epa=("epa", "mean"), ypc=("yards_gained", "mean")).reset_index()
hg["opp_rush_def_rank"] = hg.defteam.map(rk(rd, True)); hg["opp_z"] = hg.defteam.map(rdz)
print(f"Hubbard: {len(h)} runs, EPA/run {h.epa.mean():+.3f}, success {h.success.mean():.0%}, YPC {h.yards_gained.mean():.1f} (league RB EPA {runs.epa.mean():+.3f}, success {runs.success.mean():.0%})")
print(hg.sort_values("opp_rush_def_rank").round(2).to_string(index=False))
top = hg[hg.opp_rush_def_rank <= 6]; rest = hg[hg.opp_rush_def_rank > 6]
print(f"  vs top-6 run D: {np.average(top.epa, weights=top.n) if len(top) else float('nan'):+.3f}; vs rest: {np.average(rest.epa, weights=rest.n):+.3f}")
y = db[db.passer_player_name == "B.Young"]
lgq = db.groupby("passer_player_name").filter(lambda d: len(d) > 150)
def split(d): return d.groupby("pressure").epa.mean()
ys, ls = split(y), split(lgq)
print(f"Young: {len(y)} db, EPA {y.epa.mean():+.3f}; clean {ys[0]:+.3f} vs league {ls[0]:+.3f}; pressured {ys[1]:+.3f} vs league {ls[1]:+.3f}; pressure rate {y.pressure.mean():.0%} (lg {lgq.pressure.mean():.0%})")
pr = db.groupby("defteam").pressure.mean(); sd = pr.std()
yg = y.groupby(["week", "defteam"]).agg(n=("epa", "size"), epa=("epa", "mean")).reset_index(); yg["opp_press_z"] = yg.defteam.map((pr - pr.mean()) / sd)
s = np.polyfit(yg.opp_press_z, yg.epa, 1, w=yg.n)[0]
qg = lgq.groupby(["game_id", "passer_player_name", "defteam"]).agg(n=("epa", "size"), epa=("epa", "mean")).reset_index(); qg["z"] = qg.defteam.map((pr - pr.mean()) / sd)
print(f"  Young per +1 SD opp pressure: {s:+.3f} EPA/db (league QBs {np.polyfit(qg.z, qg.epa, 1, w=qg.n)[0]:+.3f}); {len(y)/y.game_id.nunique():.0f} db/game")
print(yg.sort_values("opp_press_z").round(2).to_string(index=False))

print("\n=== CHI ===")
cw = db[db.passer_player_name == "C.Williams"]
qbr = db.groupby("passer_player_name").filter(lambda d: len(d) > 150).groupby("passer_player_name").epa.mean()
to = lambda d: ((d.interception == 1) | (d.fumble_lost == 1)).mean()
oop = cw[cw.is_qb_out_of_pocket == True]; inp = cw[cw.is_qb_out_of_pocket == False]
lo = lgq[lgq.is_qb_out_of_pocket == True]; li = lgq[lgq.is_qb_out_of_pocket == False]
print(f"Caleb: EPA/db {cw.epa.mean():+.3f} (rank {rk(qbr)['C.Williams']} of {len(qbr)}), cpoe {cw.cpoe.mean():+.1f}")
print(f"  out of pocket {len(oop)/len(cw):.0%} of db (lg {len(lo)/len(lgq):.0%}); TO rate OOP {to(oop):.1%} vs lg {to(lo):.1%}; in pocket {to(inp):.1%} vs lg {to(li):.1%}")
print(f"  INT-worthy rate {cw.is_interception_worthy.mean():.1%} vs lg {lgq.is_interception_worthy.mean():.1%}; fumbles lost {cw.fumble_lost.sum()}")
t = db[db.receiver_player_id.notna()].copy(); t["pos"] = t.receiver_player_id.map(pos)
wr = t[t.pos == "WR"]
ws = wr.groupby("receiver_player_name").agg(tg=("epa", "size"), epa=("epa", "mean"), yac=("yards_after_catch", "mean"),
      drop=("is_drop", "mean"), catch=("complete_pass", "mean"), team=("posteam", "first"), yds=("receiving_yards", "sum")).query("tg>=40")
ws["epa_rank"] = rk(ws.epa); ws["yds_rank"] = rk(ws.yds)
print(f"WRs with 40+ targets: {len(ws)}"); print(ws.loc[["L.Burden"]].round(3).to_string() if "L.Burden" in ws.index else ws[ws.team=="CHI"])
bt = t[(t.posteam == "CHI")]
print(f"  Burden target share {(bt.receiver_player_name=='L.Burden').mean():.0%}")
d = pl[pl.defteam == "CHI"]
dr = pl.groupby("defteam").epa.mean()
nt = pl[(pl.interception != 1) & (pl.fumble_lost != 1)]
print(f"CHI def EPA/play {d.epa.mean():+.3f} rank {rk(dr, True)['CHI']}; excluding turnovers rank {rk(nt.groupby('defteam').epa.mean(), True)['CHI']}; "
      f"takeaways {int(d.interception.sum()+d.fumble_lost.sum())} (rank {rk(pl.groupby('defteam').apply(lambda z: z.interception.sum()+z.fumble_lost.sum()))['CHI']})")
r = pd.read_csv(os.path.join(D, "roster_2026.csv")); print(r[r.full_name.str.contains("Simmons", na=False)][["full_name", "team", "position", "gsis_id"]].to_string(index=False))
