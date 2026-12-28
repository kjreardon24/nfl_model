"""How much should injury points count? Backtest weeks 3-16, stats + injuries only.

For each week: the model's walk-forward line (no look-ahead), plus injury points
computed from that week's report, depth chart and earlier snap counts. Tries a
grid of scales for the QB part and the other-players part.
Usage: python3 analysis/injury_backtest.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, pandas as pd
import nfl_model as m

games, epa = m.load_games(), m.load_epa()
last = int(games[games.result.notna()].week.max())
feat, _, _ = m.build_feature_table(games[games.week <= last], epa)
wf = m.walk_forward(feat)
wf = wf[wf.result.notna() & (wf.home_win != 0.5)].copy()
inj = {w: m.injury_points(w, games) for w in sorted(wf.week.unique())}
part = lambda w, t, k: inj[w].get(t, {}).get(k, 0.0)
wf["qb"] = [part(w, h, "qb") - part(w, a, "qb") for w, h, a in zip(wf.week, wf.home_team, wf.away_team)]
wf["other"] = [part(w, h, "other") - part(w, a, "other") for w, h, a in zip(wf.week, wf.home_team, wf.away_team)]
y = wf.home_win.values


def score(qs, os_):
    p, eq = zip(*[m.blend(p0, qs * q + os_ * o) for p0, q, o in zip(wf.p_home, wf.qb, wf.other)])
    p = np.clip(np.array(p), 0.01, 0.99)
    margin = np.array(eq) + qs * wf.qb.values + os_ * wf.other.values
    return (np.mean((p > 0.5) == (y == 1)), np.mean((p - y) ** 2),
            -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)), np.mean(np.abs(margin - wf.result.values)))


print(f"weeks 3-{last}, {len(wf)} games; games with a QB adjustment of 1+ point: {(wf.qb.abs() >= 1).sum()}")
print("QB scale  other scale   accuracy   brier    logloss   avg miss (pts)")
for qs in [0, 0.25, 0.4, 0.5, 0.75, 1.0]:
    for os_ in [0, 0.5, 1.0, 1.5]:
        a, b, l, mae = score(qs, os_)
        print(f"   {qs:4.2f}       {os_:4.2f}      {a:6.1%}   {b:.4f}   {l:.4f}     {mae:.2f}")
big = wf[wf.qb.abs() >= 1]
resid = big.result - [m.blend(p, 0)[1] for p in big.p_home]
print(f"\nGames with a 1+ point QB adjustment ({len(big)}): slope of (actual - model line) on QB points = "
      f"{np.polyfit(big.qb, resid, 1)[0]:+.2f}  (1.0 = the QB points were the right size)")
