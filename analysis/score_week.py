"""Score a week: stats-only line, + injuries, + your opinions, vs the betting line.

Usage: python3 analysis/score_week.py 15
Uses only data from before that week (the same picks the model would have made).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
import nfl_model as m

week = int(sys.argv[1])
games, epa = m.load_games(), m.load_epa()
teams = sorted(set(games.home_team) | set(games.away_team))
r = m.fit_ratings(games[(games.week < week) & games.result.notna()], epa[epa.week < week], teams)
feat, _, _ = m.build_feature_table(games[games.week <= week], epa)
clf = m.fit_win_model(feat[(feat.week < week) & feat.result.notna()])
op = m.load_opinions(os.path.join(m.HERE, "opinions.yaml"))
prof = m.team_profiles(week)
inj = m.injury_points(week, games, op)
starters = {t: v["starter"] for t, v in inj.items()}
elim = m.eliminated_teams(games, week) | set(op.get("eliminated") or [])

rows = []
for _, g in games[games.week == week].iterrows():
    pm, pe = m.matchup_features(r, g.home_team, g.away_team, g.neutral)
    p0 = clf.predict_proba([[pm, pe]])[0, 1]
    adj, _ = m.opinion_points(op, week, g.home_team, g.away_team, prof, starters)
    ia = m.injury_game_points(inj, g.home_team, g.away_team) + m.playoff_points(elim, week, g.home_team, g.away_team)
    _, eq = m.blend(p0, 0.0)
    rows.append(dict(g=g, stats=eq, inj=eq + ia, opin=eq + ia + adj))   # expected HOME margins


def ats(model_margin, line, result):
    """Against the spread: does the side the model prefers vs the line cover?"""
    if pd.isna(line) or pd.isna(result) or abs(model_margin - line) < 1e-9:
        return None
    side = 1 if model_margin > line else -1          # +1 = model likes home vs the line
    cover = result - line
    return None if cover == 0 else (side * cover > 0)  # None = push


out, tally = [], {f"{a}_{b}": [] for a in ["win", "err", "ats"] for b in "sivo"}
for x in rows:
    g = x["g"]
    res, line = g.result, g.spread_line
    final = pd.notna(res)
    mk = lambda ok: "" if ok is None else ("✓" if ok else "✗")
    win = lambda mar: None if not final or res == 0 else ((mar > 0) == (res > 0))
    a_s, a_i, a_o = ats(x["stats"], line, res), ats(x["inj"], line, res), ats(x["opin"], line, res)
    out.append(dict(game=f"{g.away_team} @ {g.home_team}",
                    score=f"{int(g.away_score)}-{int(g.home_score)}" if final else "not final",
                    actual=m.spread_str(g, res) if final else "",
                    stats_line=f"{m.spread_str(g, x['stats'])} {mk(win(x['stats']))}",
                    your_line=f"{m.spread_str(g, x['opin'])} {mk(win(x['opin']))}",
                    vegas=f"{m.market_str(g)} {mk(win(line) if pd.notna(line) and line != 0 else None)}",
                    ats_you=mk(a_o)))
    if final:
        for k, mar in [("s", x["stats"]), ("i", x["inj"]), ("o", x["opin"])] + ([("v", line)] if pd.notna(line) else []):
            if res != 0 and mar != 0:
                tally["win_" + k].append((mar > 0) == (res > 0))
            tally["err_" + k].append(abs(mar - res))
        for k, a in [("s", a_s), ("i", a_i), ("o", a_o)]:
            if a is not None:
                tally["ats_" + k].append(a)

print(f"Week {week} results (✓/✗ = picked the winner; ats_you = your line vs Vegas, against the spread)")
print(pd.DataFrame(out).to_string(index=False))
n = len(tally["err_s"])
pct = lambda v: f"{np.mean(v):.0%} ({sum(v)}-{len(v) - sum(v)})" if v else "n/a"
print(f"\n{n} completed games            winners      avg miss (pts)   vs Vegas line (ATS)")
print(f"  stats only          {pct(tally['win_s']):>13}      {np.mean(tally['err_s']):5.1f}         {pct(tally['ats_s'])}")
print(f"  + injuries/playoffs {pct(tally['win_i']):>13}      {np.mean(tally['err_i']):5.1f}         {pct(tally['ats_i'])}")
print(f"  + your opinions     {pct(tally['win_o']):>13}      {np.mean(tally['err_o']):5.1f}         {pct(tally['ats_o'])}")
print(f"  Vegas line          {pct(tally['win_v']):>13}      {np.mean(tally['err_v']):5.1f}")
