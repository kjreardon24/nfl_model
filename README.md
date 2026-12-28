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
```

## Files

- `nfl_model.py`: data loading, team ratings (ridge regression on score margins
  and EPA), win model, walk-forward backtest, opinion adjustments.
- `opinions.yaml`: your team, player, matchup and game-specific adjustments.
- `analysis/`: one-off scripts used to check opinions against the data.
  Some need the 2024/2025 play-by-play files, which `--refresh` does not download.
