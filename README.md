# NFL game model (2026 season)

Predicts NFL point spreads from this season's stats only, then adjusts them
with your own opinions from `opinions.yaml`. Betting lines are shown for
comparison, never used as an input.

## Setup

```bash
pip install -r requirements.txt
python3 nfl_model.py --refresh   # downloads nflverse data into data/
```

## Use

```bash
python3 nfl_model.py                 # next week's lines, with your opinions
python3 nfl_model.py --week 16       # a specific week
python3 nfl_model.py --stats-only    # ignore opinions.yaml
python3 analysis/score_week.py 15    # grade a finished week vs Vegas
python3 analysis/injury_backtest.py  # re-check how much injury points should count
```

## Injuries (automatic)

Each run reads the official NFL injury reports, weekly rosters (IR), snap counts
and depth charts from nflverse. For each team it compares this week's expected
lineup with the lineup behind its season stats:

- **QB:** the depth chart's top healthy QB. Only a *change* of starter counts:
  (his EPA/dropback, shrunk toward backup level) minus the season's QB mix, times
  dropbacks per game, at half strength (`QB_SCALE`).
- **Everyone else:** position value x share of snaps this season x chance he sits
  (Out 1.0, Doubtful 0.9, Questionable 0.3, IR 1.0), capped at 3 points per team.
- Before Wednesday's report, last week's report stands in (marked provisional).
- Players already named in `opinions.yaml` are skipped, so nothing counts twice.
- Opinions tagged `qb: "Name"` switch off when that QB isn't expected to start;
  `qb_change: true` means the opinion already covers the QB change.

## Playoff elimination

When exactly one team is mathematically eliminated (it can't make the playoffs
even by winning out), it gets 1.5 points against it, through week 17. Games where
both or neither team is eliminated are unchanged. History (2021-2026, weeks
10-17): eliminated teams did 2.7 points worse than a stats-only model expected;
in week 18 the effect reversed, so it is off then. The check doesn't break ties,
so add teams knocked out by a tiebreaker under `eliminated:` in `opinions.yaml`.

Backtest (weeks 3-16): QB-change points pointed the right way but helped the win
probabilities very little; the other-player points helped slightly.

## Files

- `nfl_model.py`: data loading, team ratings (ridge regression on score margins
  and EPA), win model, walk-forward backtest, opinion adjustments.
- `opinions.yaml`: your team, player, matchup and game-specific adjustments.
- `analysis/`: one-off scripts used to check opinions against the data.
  Some need the 2024/2025 play-by-play files, which `--refresh` does not download.
