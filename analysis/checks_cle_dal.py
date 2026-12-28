import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
print("=== CLE ===")
print(db[db.posteam == "CLE"].groupby(["week", "passer_player_name"]).size().unstack(fill_value=0).to_string())
qb_report("S.Sanders")
print(rec_table("CLE").to_string())
print(team_games("CLE").to_string(index=False))
hw = set(games[games.home_team == "CLE"].game_id)
def_split("CLE", pl.game_id.isin(hw), "home"); def_split("CLE", ~pl.game_id.isin(hw), "away")
lh = pl.assign(h=pl.defteam == pl.home_team).groupby("h").epa.mean(); print(f"  league D EPA home {lh[True]:+.3f} away {lh[False]:+.3f}")
d = pl[pl.defteam == "CLE"]
print(f"  CLE def rank {rk(opp_def, True)['CLE']}; game-to-game SD of CLE def EPA {d.groupby('game_id').epa.mean().std():.3f} vs league avg team {pl.groupby(['defteam','game_id']).epa.mean().groupby('defteam').std().mean():.3f}")
print(f"  CLE run stuff rate rank {rk(runs.groupby('defteam').stuff.mean())['CLE']}, pressure rank {rk(db.groupby('defteam').pressure.mean())['CLE']}")

print("\n=== DAL ===")
q = qb_report("D.Prescott")
pq = q[q.pressure == 1]; lq = QB[QB.pressure == 1]
print(f"  Dak pressured: sack {pq.sack.mean():.0%} (lg {lq.sack.mean():.0%}), INT-worthy {pq.is_interception_worthy.mean():.1%} (lg {lq.is_interception_worthy.mean():.1%}), out-of-pocket {pq.is_qb_out_of_pocket.mean():.0%}")
print(q.groupby(["week", "defteam"]).agg(db=("epa", "size"), epa=("epa", "mean"), pressure=("pressure", "mean"), sacks=("sack", "sum")).round(2).to_string())
print(team_games("DAL").to_string(index=False))
print(f"  DAL def rank {rk(opp_def, True)['DAL']} (TEN {rk(opp_def, True)['TEN']}); pass D {rk(db.groupby('defteam').epa.mean(), True)['DAL']}, run D {rk(runs.groupby('defteam').epa.mean(), True)['DAL']}; "
      f"explosive passes allowed (20+) rank {rk(db[db.yards_gained>=20].groupby('defteam').size(), True)['DAL']}")
print("  worst 4 defenses:", opp_def.sort_values(ascending=False).head(4).round(3).to_dict())
print(f"  DAL off rank {rk(opp_off)['DAL']}")
wk, ids = player_weeks("Caleb Downs"); print("  Downs weeks:", wk)
fg = p[p.field_goal_attempt == 1].copy(); fg["made"] = (fg.field_goal_result == "made").astype(int)
fg["bucket"] = pd.cut(fg.kick_distance, [0, 39, 49, 54, 70])
lgr = fg.groupby("bucket", observed=True).made.mean()
a = fg[fg.kicker_player_name == "B.Aubrey"]
a = a.assign(exp=a.bucket.map(lgr).astype(float))
print(f"Aubrey: {int(a.made.sum())}/{len(a)} FG ({a.made.mean():.0%}); league-expected makes at his distances {a.exp.sum():.1f}; "
      f"points lost vs avg kicker {3*(a.made.sum()-a.exp.sum()):+.1f} over {a.game_id.nunique()} g; by distance:")
print(a.groupby("bucket", observed=True).agg(att=("made", "size"), made=("made", "sum")).assign(lg=lgr.round(2)).to_string())
xp = p[(p.extra_point_attempt == 1) & (p.kicker_player_name == "B.Aubrey")]
print(f"  XP {int((xp.extra_point_result=='good').sum())}/{len(xp)}")
