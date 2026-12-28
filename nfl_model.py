"""
NFL game winner model built ONLY from current-season (2026) statistics.

Data: nflverse (schedule/results + play-by-play), downloaded by fetch_data().

Method
------
For any week W, team ratings are fit using only 2026 games from weeks < W:
  1. Margin rating   : home_margin = HFA + R[home] - R[away]         (ridge regression)
  2. EPA ratings     : epa/play = mu + hfa*is_home + OFF[offense] + DEF[defense]
                       (ridge regression on per-game, per-offense EPA/play,
                        dropbacks + designed runs only)
Ridge shrinkage pulls teams toward average, which matters a lot early in the
season when there are only a few games.

These give two pre-game features per matchup:
  - pred_margin : expected home margin from the margin ratings
  - pred_epa    : expected home net EPA/play edge
A logistic regression maps features -> P(home team wins). It is trained only on
earlier 2026 games, using the ratings that were available *before* each of those
games (no look-ahead), so the backtest is an honest out-of-sample test.

Vegas spreads are loaded only as a benchmark for comparison, never as an input.
"""
import argparse
import os
import sys
import urllib.request
from statistics import NormalDist

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEASON = 2026
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
ROSTER_URL = ("https://github.com/nflverse/nflverse-data/releases/download/rosters/"
              f"roster_{SEASON}.csv")
FTN_URL = ("https://github.com/nflverse/nflverse-data/releases/download/ftn_charting/"
           f"ftn_charting_{SEASON}.parquet")   # hand-charted play details, used by analysis/
PBP_URL = ("https://github.com/nflverse/nflverse-data/releases/download/pbp/"
           f"play_by_play_{SEASON}.parquet")
NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download/"
INJURY_URL = NFLVERSE + f"injuries/injuries_{SEASON}.csv"              # official NFL injury reports
WEEKLY_ROSTER_URL = NFLVERSE + f"weekly_rosters/roster_weekly_{SEASON}.csv"   # who is on IR each week
SNAPS_URL = NFLVERSE + f"snap_counts/snap_counts_{SEASON}.parquet"     # share of snaps each player plays
DEPTH_URL = NFLVERSE + f"depth_charts/depth_charts_{SEASON}.csv"       # daily depth charts (big; QBs kept)

MARGIN_ALPHA = 6.0    # shrinkage, in "games" of regression to the mean
EPA_ALPHA = 4.0
BLOWOUT_MARGIN = 14      # 4th-quarter score gap (points) that counts as garbage time
GARBAGE_WEIGHT = 0.33    # how much those plays count vs a normal play (1 = fully, 0 = ignored)
FIRST_PRED_WEEK = 3   # need a couple of weeks of data before rating teams
LOGIT_C = 1.0


# --------------------------------------------------------------------------- data
def fetch_data(refresh=False):
    os.makedirs(DATA, exist_ok=True)
    for url, name in [(GAMES_URL, "games.csv"), (PBP_URL, f"pbp_{SEASON}.parquet"),
                      (ROSTER_URL, f"roster_{SEASON}.csv"), (FTN_URL, f"ftn_{SEASON}.parquet"),
                      (INJURY_URL, f"injuries_{SEASON}.csv"),
                      (WEEKLY_ROSTER_URL, f"roster_weekly_{SEASON}.csv"),
                      (SNAPS_URL, f"snap_counts_{SEASON}.parquet")]:
        path = os.path.join(DATA, name)
        if refresh or not os.path.exists(path):
            print(f"downloading {name} ...", file=sys.stderr)
            urllib.request.urlretrieve(url, path)
    # The depth chart file is ~90 MB (a snapshot every day); keep only the QB rows.
    path = os.path.join(DATA, f"qb_depth_{SEASON}.parquet")
    if refresh or not os.path.exists(path):
        print("downloading depth charts (large) ...", file=sys.stderr)
        tmp = path + ".csv.tmp"
        urllib.request.urlretrieve(DEPTH_URL, tmp)
        d = pd.read_csv(tmp, usecols=["dt", "team", "player_name", "gsis_id", "pos_abb", "pos_rank"])
        d = d[d.pos_abb == "QB"].copy()
        d["dt"] = pd.to_datetime(d.dt, utc=True)
        d.drop(columns="pos_abb").to_parquet(path)
        os.remove(tmp)


def load_games():
    g = pd.read_csv(os.path.join(DATA, "games.csv"))
    g = g[(g.season == SEASON) & (g.game_type == "REG")].copy()
    g["neutral"] = (g.location == "Neutral").astype(int)
    g["home_win"] = np.where(g.result > 0, 1.0, np.where(g.result < 0, 0.0, 0.5))
    return g.reset_index(drop=True)


def load_epa(garbage_weight=None):
    """Per game, per offense: EPA/play on dropbacks and designed runs.

    Plays in the 4th quarter (or OT) with the score gap at BLOWOUT_MARGIN+ count
    only garbage_weight as much as other plays: the leading team plays it safe and
    the trailing team faces soft prevent defense, so those plays say less about
    how good either team is."""
    if garbage_weight is None:
        garbage_weight = GARBAGE_WEIGHT
    p = pd.read_parquet(os.path.join(DATA, f"pbp_{SEASON}.parquet"),
                        columns=["game_id", "week", "posteam", "defteam", "home_team",
                                 "epa", "pass", "rush", "season_type", "qtr", "score_differential"])
    p = p[(p.season_type == "REG") & p.epa.notna() & ((p["pass"] == 1) | (p["rush"] == 1))].copy()
    blowout = (p.qtr >= 4) & (p.score_differential.abs() >= BLOWOUT_MARGIN)
    p["w"] = np.where(blowout, garbage_weight, 1.0)
    p["w_epa"] = p.w * p.epa
    agg = (p.groupby(["game_id", "week", "posteam", "defteam", "home_team"])
             .agg(w_epa=("w_epa", "sum"), plays=("w", "sum")).reset_index())
    # Weighted average EPA; "plays" is now the weighted play count, so a game with a
    # long garbage-time stretch also counts a bit less in the ratings fit.
    agg["epa"] = agg.w_epa / agg.plays
    agg = agg.drop(columns="w_epa")
    agg["is_home"] = (agg.posteam == agg.home_team).astype(float)
    # No home-field credit at neutral sites (matches the margin model)
    neutral_ids = set(load_games().query("neutral == 1").game_id)
    agg.loc[agg.game_id.isin(neutral_ids), "is_home"] = 0.0
    return agg


# ------------------------------------------------------------------------ ratings
def _team_matrix(teams, plus, minus=None):
    idx = {t: i for i, t in enumerate(teams)}
    X = np.zeros((len(plus), len(teams)))
    for r, t in enumerate(plus):
        X[r, idx[t]] += 1
    if minus is not None:
        for r, t in enumerate(minus):
            X[r, idx[t]] -= 1
    return X


def fit_ratings(games_played, epa_played, teams):
    """Return dict of team ratings fit on the games passed in."""
    gp = games_played
    # Margin ratings
    X = _team_matrix(teams, gp.home_team.values, gp.away_team.values)
    home = (1 - gp.neutral.values)[:, None]
    m = Ridge(alpha=MARGIN_ALPHA, fit_intercept=False)
    m.fit(np.hstack([X, home]), gp.result.values)
    margin = dict(zip(teams, m.coef_[:-1]))
    hfa = m.coef_[-1]

    # EPA ratings: columns = offense teams, defense teams, is_home
    ep = epa_played
    Xo = _team_matrix(teams, ep.posteam.values)
    Xd = _team_matrix(teams, ep.defteam.values)
    e = Ridge(alpha=EPA_ALPHA, fit_intercept=True)
    e.fit(np.hstack([Xo, Xd, ep.is_home.values[:, None]]), ep.epa.values,
          sample_weight=ep.plays.values / ep.plays.mean())
    n = len(teams)
    off = dict(zip(teams, e.coef_[:n]))
    dfn = dict(zip(teams, e.coef_[n:2 * n]))   # EPA allowed vs avg (lower = better)
    epa_hfa = e.coef_[-1]
    return dict(margin=margin, hfa=hfa, off=off, dfn=dfn, epa_hfa=epa_hfa)


def matchup_features(r, home, away, neutral):
    h = 0 if neutral else 1
    pred_margin = r["margin"][home] - r["margin"][away] + h * r["hfa"]
    home_off = r["off"][home] + r["dfn"][away]
    away_off = r["off"][away] + r["dfn"][home]
    # In the EPA model only the home OFFENSE gets the home term (is_home=1);
    # the away offense gets nothing, so the edge is counted once, not twice.
    pred_epa = home_off - away_off + h * r["epa_hfa"]
    return pred_margin, pred_epa


# ----------------------------------------------------------------------- pipeline
def build_feature_table(games, epa):
    """Pre-game features for every game from FIRST_PRED_WEEK on (no look-ahead)."""
    teams = sorted(set(games.home_team) | set(games.away_team))
    rows, ratings_by_week = [], {}
    for wk in sorted(games.week.unique()):
        if wk < FIRST_PRED_WEEK:
            continue
        played = games[(games.week < wk) & games.result.notna()]
        if played.empty:
            continue
        r = fit_ratings(played, epa[epa.week < wk], teams)
        ratings_by_week[wk] = r
        for _, g in games[games.week == wk].iterrows():
            pm, pe = matchup_features(r, g.home_team, g.away_team, g.neutral)
            rows.append(dict(game_id=g.game_id, week=wk, home_team=g.home_team,
                             away_team=g.away_team, neutral=g.neutral,
                             pred_margin=pm, pred_epa=pe, result=g.result,
                             home_win=g.home_win, spread_line=g.spread_line))
    return pd.DataFrame(rows), ratings_by_week, teams


FEATURES = ["pred_margin", "pred_epa"]


def fit_win_model(train):
    train = train[train.home_win != 0.5]
    # Standardize each feature (mean 0, SD 1) first, so the penalty treats them
    # equally. pred_epa is ~50x smaller in scale than pred_margin and was being
    # penalized to ~0 without this.
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=LOGIT_C))
    clf.fit(train[FEATURES].values, train.home_win.values)
    return clf


def fallback_prob(df):
    # Before there are enough out-of-sample games to train the logistic model,
    # use a standard margin -> probability mapping (NFL margin sd ~ 13.5 pts).
    from math import erf, sqrt
    return df.pred_margin.apply(lambda m: 0.5 * (1 + erf(m / (13.5 * sqrt(2)))))


def walk_forward(feat, min_train=40):
    out = []
    for wk in sorted(feat.week.unique()):
        cur = feat[feat.week == wk].copy()
        train = feat[(feat.week < wk) & feat.result.notna()]
        if len(train) >= min_train:
            cur["p_home"] = fit_win_model(train).predict_proba(cur[FEATURES].values)[:, 1]
        else:
            cur["p_home"] = fallback_prob(cur)
        out.append(cur)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------- reporting
def evaluate(pred):
    d = pred[pred.result.notna() & (pred.home_win != 0.5)].copy()
    y = d.home_win.values
    p = d.p_home.clip(0.01, 0.99).values

    def stats(prob):
        acc = np.mean((prob > 0.5) == (y == 1))
        brier = np.mean((prob - y) ** 2)
        ll = -np.mean(y * np.log(prob) + (1 - y) * np.log(1 - prob))
        return acc, brier, ll

    print(f"\nWalk-forward backtest, weeks {d.week.min()}-{d.week.max()} "
          f"({len(d)} games, ties excluded)")
    print(f"{'model':<28}{'accuracy':>10}{'brier':>8}{'logloss':>9}")
    a, b, l = stats(p)
    print(f"{'This model (2026 stats)':<28}{a:>10.1%}{b:>8.3f}{l:>9.3f}")
    a, b, l = stats(np.full_like(p, 0.55))
    print(f"{'Always pick home (55%)':<28}{a:>10.1%}{b:>8.3f}{l:>9.3f}")
    v = d.spread_line.notna()
    if v.any():
        # nflverse spread_line > 0 means home team favored
        vacc = np.mean((d.spread_line[v].values > 0) == (y[v.values] == 1))
        print(f"{'Vegas favorite (benchmark)':<28}{vacc:>10.1%}{'':>8}{'':>9}")
    print("\nAccuracy by week:")
    by = d.assign(correct=((d.p_home > 0.5) == (d.home_win == 1))).groupby("week").correct
    print("  " + "  ".join(f"W{w}:{m:.0%}" for w, m in by.mean().items()))


def print_rankings(r, teams, top=32):
    t = pd.DataFrame({"team": teams,
                      "margin_rating": [r["margin"][x] for x in teams],
                      "off_epa": [r["off"][x] for x in teams],
                      "def_epa_allowed": [r["dfn"][x] for x in teams]})
    t["net_epa"] = t.off_epa - t.def_epa_allowed
    t = t.sort_values("margin_rating", ascending=False).reset_index(drop=True)
    t.index += 1
    print(f"\nTeam ratings (opponent-adjusted; home-field = {r['hfa']:.1f} pts)")
    print(t.head(top).to_string(float_format=lambda x: f"{x:+.3f}" if abs(x) < 1 else f"{x:+.1f}"))


# ---------------------------------------------------------- team stat profiles
PROFILE_STATS = {
    "def_stuff_rate":    "share of opponent runs stopped at/behind the line (higher = more penetration)",
    "def_pressure_rate": "sacks + QB hits per dropback forced",
    "def_epa":           "EPA/play allowed (higher = worse defense)",
    "def_pass_epa":      "EPA/dropback allowed",
    "def_rush_epa":      "EPA/run allowed",
    "def_te_epa":        "EPA/target allowed to tight ends (higher = worse vs TEs)",
    "def_yac":           "yards after catch allowed per completion",
    "def_deep_epa":      "EPA allowed on deep passes (20+ air yards; higher = weaker vs deep balls)",
    "off_pressure_allowed": "sacks + QB hits allowed per dropback (higher = leakier O-line)",
    "off_epa":           "EPA/play on offense (higher = better offense)",
    "off_pass_epa":      "EPA/dropback on offense",
    "off_rush_epa":      "EPA/run on offense",
}


MIN_RELIABILITY = 0.10   # floor on how much of a stat's team-to-team spread we treat as real


def _shrunk_means(values, groups):
    """Team averages of a play-level stat, raw and shrunk toward the league average.

    Some stats rest on few plays (about 46 deep passes per defense), so part of the
    spread between teams is luck. Estimate how much: the spread we would see from
    luck alone is the play-to-play variance / plays, averaged over teams. Whatever
    spread is left over is real. Each team is pulled toward the league average by
    n / (n + k), k = noise variance / real variance: the same idea as ridge."""
    ok = values.notna()
    by_team = values[ok].groupby(groups[ok])
    raw, n = by_team.mean(), by_team.size()
    play_var = by_team.var().mean()           # typical play-to-play variance
    observed = raw.var()                      # spread between team averages
    noise = (play_var / n).mean()             # spread expected from luck alone
    real = max(observed - noise, MIN_RELIABILITY * observed)
    k = play_var / real
    league = raw.mean()
    shrunk = league + (raw - league) * n / (n + k)
    return raw, shrunk, real / observed


def team_profiles(before_week):
    """Season-to-date team stats (weeks < before_week), as z-scores across teams.

    Column `stat` is the plain z-score: where a team ranks (used by cutoff rules).
    Column `stat_shrunk` is the same team average shrunk for luck, still in units of
    the stat's observed SD (used by sliding points-per-SD rules), so noisy stats give
    smaller values. prof.attrs["reliability"] holds the share of each stat's spread
    that looks real."""
    p = pd.read_parquet(os.path.join(DATA, f"pbp_{SEASON}.parquet"),
                        columns=["week", "posteam", "defteam", "epa", "pass", "rush", "qb_scramble",
                                 "yards_gained", "sack", "qb_hit", "season_type", "complete_pass",
                                 "yards_after_catch", "receiver_player_id", "air_yards"])
    p = p[(p.season_type == "REG") & (p.week < before_week) & p.epa.notna()]
    db = p[p["pass"] == 1]
    runs = p[(p.rush == 1) & (p.qb_scramble != 1)]
    plays = p[(p["pass"] == 1) | (p.rush == 1)]
    pos = (pd.read_csv(os.path.join(DATA, f"roster_{SEASON}.csv"), usecols=["gsis_id", "position"])
             .drop_duplicates("gsis_id").set_index("gsis_id").position)
    te = db[db.receiver_player_id.map(pos) == "TE"]
    comp = db[db.complete_pass == 1]
    deep = db[db.air_yards >= 20]
    pressured = ((db.sack == 1) | (db.qb_hit == 1)).astype(float)
    stuffed = (runs.yards_gained <= 0).astype(float)
    # stat -> (one value per play, the team each play counts toward)
    per_play = {
        "def_te_epa": (te.epa, te.defteam),
        "def_yac": (comp.yards_after_catch, comp.defteam),
        "def_deep_epa": (deep.epa, deep.defteam),
        "off_pressure_allowed": (pressured, db.posteam),
        "def_stuff_rate": (stuffed, runs.defteam),
        "def_pressure_rate": (pressured, db.defteam),
        "def_epa": (plays.epa, plays.defteam),
        "def_pass_epa": (db.epa, db.defteam),
        "def_rush_epa": (runs.epa, runs.defteam),
        "off_epa": (plays.epa, plays.posteam),
        "off_pass_epa": (db.epa, db.posteam),
        "off_rush_epa": (runs.epa, runs.posteam),
    }
    cols, reliability = {}, {}
    for stat, (values, groups) in per_play.items():
        raw, shrunk, reliability[stat] = _shrunk_means(values, groups)
        league, sd = raw.mean(), raw.std()
        cols[stat] = (raw - league) / sd
        cols[stat + "_shrunk"] = (shrunk - league) / sd
    prof = pd.DataFrame(cols)
    prof.attrs["reliability"] = reliability
    return prof


# ----------------------------------------------------------------------- injuries
# The ratings describe each team as it played on average this season. Injuries
# change who plays this week, so each team gets points for the difference
# between this week's expected lineup and its season-average lineup.
QB_SHRINK = 200          # dropbacks of evidence before trusting a QB's own EPA/dropback
QB_PRIOR = None          # EPA/dropback assumed for a QB with no track record (None = from data)
QB_SCALE = 0.5           # backtest wk3-16: real margins moved ~half the computed QB points
OTHER_SCALE = 1.0        # backtest: small help at 1.0
OTHER_TEAM_CAP = 3.0     # most points non-QB injuries can cost one team in one game
STATUS_WEIGHT = {"Out": 1.0, "Doubtful": 0.9, "Questionable": 0.3, "IR": 1.0}
# Points a full-time starter is worth vs his backup (a rough, deliberately small
# default; star players are better handled as an opinion in opinions.yaml).
POSITION_POINTS = {"WR": 0.6, "TE": 0.35, "RB": 0.25, "FB": 0.05, "T": 0.5, "G": 0.3,
                   "C": 0.35, "OL": 0.35, "DE": 0.5, "OLB": 0.45, "EDGE": 0.5, "DT": 0.35,
                   "NT": 0.3, "DL": 0.35, "LB": 0.3, "ILB": 0.3, "MLB": 0.3, "CB": 0.5,
                   "S": 0.35, "FS": 0.35, "SS": 0.35, "DB": 0.4}
DEFENSE = {"DE", "OLB", "EDGE", "DT", "NT", "DL", "LB", "ILB", "MLB", "CB", "S", "FS", "SS", "DB"}

_INJ_CACHE = {}


def _injury_data():
    """Load (once) everything the injury adjustment needs."""
    if not _INJ_CACHE:
        p = pd.read_parquet(os.path.join(DATA, f"pbp_{SEASON}.parquet"),
                            columns=["week", "posteam", "epa", "pass", "season_type",
                                     "passer_player_id", "rusher_player_id"])
        db = p[(p.season_type == "REG") & (p["pass"] == 1) & p.epa.notna()].copy()
        db["qb"] = db.passer_player_id.fillna(db.rusher_player_id)   # scrambles have no passer
        inj = pd.read_csv(os.path.join(DATA, f"injuries_{SEASON}.csv"))
        inj = inj[inj.season_type == "REG"]
        wr = pd.read_csv(os.path.join(DATA, f"roster_weekly_{SEASON}.csv"), low_memory=False,
                         usecols=["week", "team", "gsis_id", "pfr_id", "full_name", "position", "status"])
        snaps = pd.read_parquet(os.path.join(DATA, f"snap_counts_{SEASON}.parquet"))
        snaps = snaps[snaps.game_type == "REG"]
        depth = pd.read_parquet(os.path.join(DATA, f"qb_depth_{SEASON}.parquet"))
        _INJ_CACHE.update(db=db[["week", "posteam", "qb", "epa"]], inj=inj, wr=wr,
                          snaps=snaps, depth=depth)
    return _INJ_CACHE


def _unavailable(week):
    """Players who will miss (or may miss) this week, with a weight for how likely.

    Uses this week's official injury report, plus anyone on IR in the weekly roster.
    Before the report comes out (Wednesday), last week's report stands in, marked
    provisional."""
    d = _injury_data()
    inj, wr = d["inj"], d["wr"]
    report_week, provisional = week, False
    if not (inj.week == week).any():
        report_week, provisional = week - 1, True
    rep = inj[(inj.week == report_week) & inj.report_status.isin(STATUS_WEIGHT)]
    out = pd.DataFrame({"gsis_id": rep.gsis_id, "team": rep.team, "name": rep.full_name,
                        "position": rep.position, "status": rep.report_status})
    roster_week = wr.week[wr.week <= week].max()
    ir = wr[(wr.week == roster_week) & (wr.status == "RES")]
    ir = pd.DataFrame({"gsis_id": ir.gsis_id, "team": ir.team, "name": ir.full_name,
                       "position": ir.position, "status": "IR"})
    out = pd.concat([out, ir[~ir.gsis_id.isin(out.gsis_id)]], ignore_index=True)
    out["weight"] = out.status.map(STATUS_WEIGHT)
    return out, provisional


def _covered_by_opinion(op, team, name):
    """Is this player already handled by one of your opinions (by full name)?"""
    if not op or not name:
        return False
    texts = [f"{p.get('name', '')} {p.get('note', '')}" for p in op.get("players", [])
             if p.get("team") == team]
    entries = op.get("teams", {}).get(team, [])
    texts += [str(e.get("note", "")) for e in (entries if isinstance(entries, list) else [entries])
              if isinstance(e, dict)]
    return any(name in t for t in texts)


def _opinion_qbs(op, team, week):
    """QBs named (with qb:) by your opinions for this team that are active this week."""
    entries = op.get("teams", {}).get(team, []) if op else []
    return {e["qb"] for e in (entries if isinstance(entries, list) else [entries])
            if isinstance(e, dict) and e.get("qb_change") and ("weeks" not in e or week in e["weeks"])}


def injury_points(week, games, op=None):
    """Per team: points (negative = weaker than its season average) for this week's
    expected lineup, split into "qb" and "other", plus readable notes and the
    expected starting QB. Uses only information available before that week."""
    d = _injury_data()
    db = d["db"][d["db"].week < week]
    out, provisional = _unavailable(week)
    out_ids = set(out.gsis_id[out.status.isin(["Out", "Doubtful", "IR"])])
    tag = " (provisional: last week's report)" if provisional else ""

    # --- quarterbacks: expected starter vs the QB mix in this season's stats
    small = db.groupby("qb").epa.agg(["mean", "size"])
    prior = (QB_PRIOR if QB_PRIOR is not None       # backup-level QB play
             else db[db.qb.isin(small.index[small["size"] < 150])].epa.mean())
    per_game = len(db) / max(1, db.groupby(["week", "posteam"]).ngroups)  # dropbacks per game
    shrunk = lambda n, e: (n * e + QB_SHRINK * prior) / (n + QB_SHRINK)
    day = {}
    for g in games[games.week == week].itertuples():
        day[g.home_team] = day[g.away_team] = pd.Timestamp(g.gameday, tz="UTC")

    res = {}
    for team, gameday in day.items():
        notes, qb_pts, starter = [], 0.0, None
        snap = d["depth"][(d["depth"].team == team) & (d["depth"].dt < gameday)]
        chart = snap[snap.dt == snap.dt.max()].sort_values("pos_rank")
        healthy = chart[~chart.gsis_id.isin(out_ids)]
        team_db = db[db.posteam == team]
        if len(healthy) and len(team_db):
            exp_id, starter = healthy.gsis_id.iloc[0], healthy.player_name.iloc[0]
            q = team_db.groupby("qb").epa.agg(["mean", "size"])
            mix = sum(r["size"] * shrunk(r["size"], r["mean"]) for _, r in q.iterrows()) / q["size"].sum()
            n, e = (q.loc[exp_id, "size"], q.loc[exp_id, "mean"]) if exp_id in q.index else (0, prior)
            qb_pts = (shrunk(n, e) - mix) * per_game
            # Only a change of starter counts. Backtest: adjusting a team's regular
            # starter for backup games mixed into its stats made predictions worse.
            if exp_id == q["size"].idxmax():
                qb_pts = 0.0
            elif starter in _opinion_qbs(op, team, week):
                notes.append(f"QB {starter}: covered by your opinion")
                qb_pts = 0.0
            elif abs(qb_pts) >= 0.25:
                notes.append(f"QB {starter} expected to start ({n} dropbacks this season, "
                             f"{(e if n else prior):+.2f} EPA/db) vs season QB mix: {qb_pts:+.1f}")

        # --- everyone else: snap share this season x position value x chance he sits
        s = d["snaps"][(d["snaps"].team == team) & (d["snaps"].week < week)]
        pfr = d["wr"].drop_duplicates("gsis_id").set_index("gsis_id").pfr_id
        other = 0.0
        for r in out[(out.team == team) & (out.position != "QB")].itertuples():
            grp = r.position if r.position in POSITION_POINTS else None
            if grp is None:
                continue
            side = "defense" if grp in DEFENSE else "offense"
            team_snaps = s.groupby("game_id")[f"{side}_snaps"].max().sum()
            mine = s[s.pfr_player_id == pfr.get(r.gsis_id)][f"{side}_snaps"].sum()
            share = mine / team_snaps if team_snaps else 0.0
            pts = -POSITION_POINTS[grp] * share * r.weight
            if abs(pts) < 0.05:
                continue
            if _covered_by_opinion(op, team, r.name):
                notes.append(f"{r.name} ({r.status}): covered by your opinion")
                continue
            other += pts
            notes.append(f"{r.name} {r.position} {r.status}, {share:.0%} of snaps: {pts:+.2f}")
        if other < -OTHER_TEAM_CAP:
            notes.append(f"other injuries capped at -{OTHER_TEAM_CAP:g}")
            other = -OTHER_TEAM_CAP
        res[team] = dict(qb=qb_pts, other=other, starter=starter,
                         notes=[n + tag for n in notes])
    return res


def injury_game_points(res, home, away):
    """Injury points in the HOME team's favor, with the calibrated scales applied."""
    pts = lambda t: QB_SCALE * res[t]["qb"] + OTHER_SCALE * res[t]["other"] if t in res else 0.0
    return pts(home) - pts(away)


# ---------------------------------------------------------------------- playoffs
# 2021-2026, weeks 10-17: a mathematically eliminated team facing a team still
# alive did 2.7 pts worse than a stats-only model expected (85 games; overall
# -1.2 +/- 2.3 incl. week 18). In week 18 it reversed (+1.9, 42 games), most
# likely because many "alive" teams have clinched and rest starters.
ELIMINATED_POINTS = 1.5      # points against an eliminated team vs a team still alive
ELIMINATED_LAST_WEEK = 17    # no adjustment after this week (see week 18 above)
DIVISIONS = {"AFC East": ["BUF", "MIA", "NE", "NYJ"], "AFC North": ["BAL", "CIN", "CLE", "PIT"],
             "AFC South": ["HOU", "IND", "JAX", "TEN"], "AFC West": ["DEN", "KC", "LAC", "LV"],
             "NFC East": ["DAL", "NYG", "PHI", "WAS"], "NFC North": ["CHI", "DET", "GB", "MIN"],
             "NFC South": ["ATL", "CAR", "NO", "TB"], "NFC West": ["ARI", "LA", "SEA", "SF"]}
DIVISION_OF = {t: d for d, ts in DIVISIONS.items() for t in ts}


def eliminated_teams(games, week):
    """Teams that cannot make the playoffs even by winning every remaining game,
    using results before `week`. Conservative: ties in the standings are not
    broken, so a team out only on a tiebreaker is not caught (add it under
    eliminated: in opinions.yaml)."""
    played = games[(games.week < week) & games.result.notna()]
    rest = games[~games.index.isin(played.index)]
    wins = {t: 0.0 for t in DIVISION_OF}
    for r in played.itertuples():
        hw = 1.0 if r.result > 0 else 0.5 if r.result == 0 else 0.0   # a tie is half a win
        wins[r.home_team] += hw
        wins[r.away_team] += 1 - hw
    left = pd.concat([rest.home_team, rest.away_team]).value_counts()
    out = set()
    for t, div in DIVISION_OF.items():
        best = wins[t] + left.get(t, 0)            # most wins t can still reach
        ahead = [u for u, d in DIVISION_OF.items() if d[:3] == div[:3] and u != t and wins[u] > best]
        if len(ahead) >= 7:                          # 7 playoff spots, all certain to finish ahead
            out.add(t)
            continue
        if any(DIVISION_OF[u] == div for u in ahead):   # can't win the division...
            per_div = pd.Series([DIVISION_OF[u] for u in ahead]).value_counts()
            # ...and 3+ wild-card spots are certain to go to teams ahead (in a division
            # with k teams ahead, at least k - 1 of them are not its winner)
            if (per_div - 1).clip(lower=0).sum() >= 3:
                out.add(t)
    return out


def playoff_points(elim, week, home, away):
    """Points in the HOME team's favor when exactly one team is eliminated."""
    if week > ELIMINATED_LAST_WEEK or (home in elim) == (away in elim):
        return 0.0
    return ELIMINATED_POINTS if away in elim else -ELIMINATED_POINTS


# ----------------------------------------------------------------------- opinions
NFL_MARGIN_SD = 13.5   # spread of actual NFL margins around the expected margin
_ND = NormalDist(0, NFL_MARGIN_SD)


def load_opinions(path):
    if not path or not os.path.exists(path):
        return {"opinion_weight": 0.0}
    with open(path) as f:
        op = yaml.safe_load(f) or {}
    op.setdefault("opinion_weight", 1.0)
    op["teams"] = op.get("teams") or {}
    op["players"] = op.get("players") or []
    op["games"] = op.get("games") or []
    op["matchups"] = op.get("matchups") or []
    problems = check_opinions(op)
    if problems:
        print(f"\nWarning: {len(problems)} problem(s) in {os.path.basename(path)}:")
        for msg in problems:
            print("  - " + msg)
    return op


NFL_TEAMS = {"ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET",
             "GB", "HOU", "IND", "JAX", "KC", "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO",
             "NYG", "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS"}   # nflverse codes
ALLOWED_KEYS = {
    "team":    {"points", "weeks", "venue", "note", "qb", "qb_change"},
    "player":  {"name", "team", "points", "weeks", "note"},
    "matchup": {"team", "opp_stat", "points", "points_per_sd", "if_above", "if_below", "weeks", "note",
                "qb"},
    "game":    {"game", "favor", "points", "week", "note"},
}


def check_opinions(op):
    """Look for typos in the opinions file. Fixes what it safely can (a single week
    written as a number) and drops entries that would crash the model; everything
    else is only reported. Returns a list of messages."""
    problems = []

    def is_num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    def check_entry(e, kind, where):
        """Shared checks for one entry (a dict). Returns False if it must be dropped."""
        for key in set(e) - ALLOWED_KEYS[kind]:
            hint = ' (did you mean "weeks"?)' if key == "week" else ""
            problems.append(f'{where}: unknown key "{key}"{hint}; it is ignored')
        if "weeks" in e:
            if is_num(e["weeks"]):
                e["weeks"] = [int(e["weeks"])]       # "weeks: 14" -> [14]
            elif not (isinstance(e["weeks"], list) and all(is_num(w) for w in e["weeks"])):
                problems.append(f"{where}: weeks must be a list like [14, 15]; entry skipped")
                return False
        for key in ("points", "points_per_sd", "if_above", "if_below"):
            if key in e and not is_num(e[key]):
                problems.append(f'{where}: {key} must be a number, got "{e[key]}"; entry skipped')
                return False
        return True

    def check_team(team, where):
        if team is False:
            problems.append(f'{where}: YAML read an unquoted NO as False; write it as "NO"')
        elif team not in NFL_TEAMS:
            problems.append(f'{where}: unknown team "{team}" (use codes like JAX, LA, LAC); it will never apply')

    # YAML reads an unquoted NO (Saints) as False: put the team code back.
    if False in op["teams"]:
        check_team(False, "teams")
        op["teams"]["NO"] = op["teams"].pop(False)
    for section in ("players", "matchups"):
        for e in op[section]:
            if e.get("team") is False:
                check_team(False, f"{section} ({e.get('name', e.get('opp_stat', '?'))})")
                e["team"] = "NO"
    for e in op["games"]:
        if e.get("favor") is False:
            check_team(False, "games (favor)")
            e["favor"] = "NO"

    for t in op.get("eliminated") or []:
        check_team(t, "eliminated")
    for key in set(op) - {"opinion_weight", "teams", "players", "games", "matchups", "eliminated"}:
        problems.append(f'top level: unknown section "{key}"; it is ignored')
    if not is_num(op["opinion_weight"]):
        problems.append(f'opinion_weight must be a number; using 1.0')
        op["opinion_weight"] = 1.0

    for team, v in op["teams"].items():
        check_team(team, f"teams.{team}")
        entries = v if isinstance(v, list) else [v]
        kept = []
        for i, e in enumerate(entries):
            where = f"teams.{team}[{i}]"
            if not isinstance(e, dict):
                e = {"points": e}
            if "points" not in e:
                problems.append(f"{where}: no points; entry skipped")
                continue
            if e.get("venue") not in (None, "home", "away"):
                problems.append(f'{where}: venue must be home or away, got "{e["venue"]}"; it is ignored')
            if check_entry(e, "team", where):
                kept.append(e)
        op["teams"][team] = kept

    kept = []
    for i, e in enumerate(op["players"]):
        where = f"players[{i}] ({e.get('name', '?')})"
        if "team" not in e or "points" not in e:
            problems.append(f"{where}: needs team and points; entry skipped")
            continue
        check_team(e["team"], where)
        if check_entry(e, "player", where):
            kept.append(e)
    op["players"] = kept

    kept = []
    for i, e in enumerate(op["matchups"]):
        where = f"matchups[{i}] ({e.get('team', '?')} {e.get('opp_stat', '?')})"
        if "team" not in e or e.get("opp_stat") not in PROFILE_STATS:
            problems.append(f'{where}: needs a team and an opp_stat from: {", ".join(PROFILE_STATS)}; entry skipped')
            continue
        if ("points" in e) == ("points_per_sd" in e):
            problems.append(f"{where}: give exactly one of points (with a cutoff) or points_per_sd; entry skipped")
            continue
        if "points" in e and not ("if_above" in e or "if_below" in e):
            problems.append(f"{where}: flat points with no if_above/if_below cutoff apply in every game vs everyone")
        if "points_per_sd" in e and ("if_above" in e or "if_below" in e):
            problems.append(f"{where}: cutoffs are ignored with points_per_sd")
        if "if_above" in e and "if_below" in e:
            problems.append(f"{where}: both if_above and if_below in one entry; use two entries")
        check_team(e["team"], where)
        if check_entry(e, "matchup", where):
            kept.append(e)
    op["matchups"] = kept

    kept = []
    for i, e in enumerate(op["games"]):
        where = f"games[{i}] ({e.get('game', '?')})"
        sides = [x.strip() for x in str(e.get("game", "")).split("@")]
        if len(sides) != 2 or "favor" not in e or "points" not in e:
            problems.append(f'{where}: needs game: "AWAY @ HOME", favor and points; entry skipped')
            continue
        for team in sides:
            check_team(team, where)
        if e["favor"] not in sides:
            problems.append(f'{where}: favor "{e["favor"]}" is not one of the two teams; it will never apply')
        if "week" not in e:
            problems.append(f"{where}: no week, so it applies every time these teams meet")
        elif not is_num(e["week"]):
            problems.append(f"{where}: week must be a number; entry skipped")
            continue
        if check_entry(e, "game", where):
            kept.append(e)
    op["games"] = kept
    return problems


def opinion_points(op, week, home, away, prof=None, starters=None):
    """Points of opinion adjustment in the HOME team's favor, plus reasons.

    starters (team -> expected starting QB) switches off opinions tagged with
    qb: "Name" when that QB is not expected to start."""
    w = float(op.get("opinion_weight", 0))
    if w == 0:
        return 0.0, []
    total, why = 0.0, []

    def add(team, pts, label):
        nonlocal total
        sign = 1 if team == home else -1 if team == away else 0
        if sign and pts:
            total += sign * w * pts
            why.append(f"{team} {w * pts:+g} ({label})")

    def qb_off(team, e):
        """True if the opinion assumes a QB who is not expected to start."""
        if "qb" not in e or not starters or starters.get(team) in (None, e["qb"]):
            return False
        if team in (home, away) and ("weeks" not in e or week in e["weeks"]):
            why.append(f"{team} opinion off ({e['qb']} not expected to start; {starters[team]} is)")
        return True

    for team, v in op["teams"].items():
        entries = v if isinstance(v, list) else [v]
        for e in entries:
            if not isinstance(e, dict):
                e = {"points": e}
            if "weeks" in e and week not in e["weeks"]:
                continue
            if qb_off(team, e):
                continue
            venue = e.get("venue")   # optional: only at home / only on the road
            if venue == "home" and team != home or venue == "away" and team != away:
                continue
            add(team, float(e["points"]), e.get("note", "team view"))
    for p in op["players"]:
        if "weeks" in p and week not in p["weeks"]:
            continue
        add(p["team"], float(p["points"]), p.get("name", "player"))
    for m in op.get("matchups", []):
        if prof is None or ("weeks" in m and week not in m["weeks"]):
            continue
        team = m["team"]
        if team not in (home, away) or qb_off(team, m):
            continue
        opp = away if team == home else home
        stat = m["opp_stat"]
        if "points" in m:   # flat adjustment, only past a cutoff: uses where the opponent ranks
            z = float(prof.loc[opp, stat])
            if ("if_above" in m and z <= m["if_above"]) or ("if_below" in m and z >= m["if_below"]):
                continue
            pts = float(m["points"])
        else:               # sliding scale: uses the luck-adjusted size of the edge
            z = float(prof.loc[opp, stat + "_shrunk"])
            pts = round(float(m["points_per_sd"]) * z, 2)
        add(team, pts, f"{m.get('note', 'matchup')}; {opp} {m['opp_stat']} {z:+.1f} SD")
    for g in op["games"]:
        if int(g.get("week", week)) != week:
            continue
        a, h = [x.strip() for x in g["game"].split("@")]
        if {a, h} == {away, home}:
            add(g["favor"], float(g["points"]), g.get("note", "game call"))
    return total, why


def blend(p_home, adj_pts):
    """Turn the model's probability into an equivalent point spread, add your
    opinion points, and turn it back into a probability."""
    p = min(max(p_home, 1e-4), 1 - 1e-4)
    equiv_margin = _ND.inv_cdf(p)
    return _ND.cdf(equiv_margin + adj_pts), equiv_margin


def market_str(g):
    # nflverse spread_line > 0 means the home team is favored by that many points
    if pd.isna(g.spread_line):
        return ""
    if g.spread_line == 0:
        return "pick'em"
    fav = g.home_team if g.spread_line > 0 else g.away_team
    return f"{fav} -{abs(g.spread_line):g}"


def spread_str(g, home_margin):
    """Expected home margin as a betting-style line: favorite, minus the points."""
    if round(home_margin, 1) == 0:
        return "pick'em"
    fav = g.home_team if home_margin > 0 else g.away_team
    return f"{fav} -{abs(home_margin):.1f}"


def predict_week(games, epa, teams, week, op):
    played = games[(games.week < week) & games.result.notna()]
    r = fit_ratings(played, epa[epa.week < week], teams)
    feat, _, _ = build_feature_table(games[games.week <= week], epa)
    train = feat[(feat.week < week) & feat.result.notna()]
    clf = fit_win_model(train)
    prof = team_profiles(week)
    inj = injury_points(week, games, op)
    starters = {t: v["starter"] for t, v in inj.items()}
    elim = eliminated_teams(games, week) | set(op.get("eliminated") or [])
    rows, notes, inj_lines = [], [], []
    for _, g in games[games.week == week].iterrows():
        pm, pe = matchup_features(r, g.home_team, g.away_team, g.neutral)
        p_model = clf.predict_proba([[pm, pe]])[0, 1]
        inj_adj = injury_game_points(inj, g.home_team, g.away_team)
        op_adj, why = opinion_points(op, week, g.home_team, g.away_team, prof, starters)
        po_adj = playoff_points(elim, week, g.home_team, g.away_team)
        adj = inj_adj + op_adj + po_adj
        p_final, eq = blend(p_model, adj)
        fav, p = (g.home_team, p_final) if p_final >= 0.5 else (g.away_team, 1 - p_final)
        mfav = g.home_team if p_model >= 0.5 else g.away_team
        game = f"{g.away_team} @ {g.home_team}" + (" (N)" if g.neutral else "")
        rows.append(dict(game=game, date=g.gameday,
                         model_line=spread_str(g, eq),
                         injuries=f"{g.home_team} {inj_adj:+.1f}" if abs(inj_adj) >= 0.05 else "",
                         playoffs=f"{g.home_team} {po_adj:+.1f}" if po_adj else "",
                         your_adj=f"{g.home_team} {op_adj:+.1f}" if op_adj else "",
                         final_line=spread_str(g, eq + adj) + (" *" if fav != mfav else ""),
                         market=market_str(g)))
        inj_notes = [f"{t}: {n}" for t in (g.away_team, g.home_team) for n in inj.get(t, {}).get("notes", [])]
        if why:
            notes.append(f"  {game}: " + "; ".join(why))
        if inj_notes:
            inj_lines.append(f"  {game}:\n" + "\n".join("      " + n for n in inj_notes))
    print(f"\nWeek {week} predictions (stats from weeks 1-{week - 1} of {SEASON}"
          + (f", your opinions at weight {op['opinion_weight']:g})" if op.get("opinion_weight") else ")"))
    print(pd.DataFrame(rows).to_string(index=False))
    print("  model_line = stats only;  injuries = this week's lineup vs season average (home team's view);")
    print(f"  playoffs = {ELIMINATED_POINTS:g} pts against an eliminated team facing a team still alive"
          + (f" (off after week {ELIMINATED_LAST_WEEK})" if week > ELIMINATED_LAST_WEEK else ""))
    print("  final_line = model + injuries + playoffs + your opinions;  * = adjustments flipped the pick")
    print(f"  eliminated: {', '.join(sorted(elim)) or 'none yet'}")
    print("  market = betting-line favorite, shown for comparison only (not a model input)")
    if notes:
        print("\nOpinion adjustments applied:")
        print("\n".join(notes))
    if inj_lines:
        print("\nInjury adjustments (before scaling):")
        print("\n".join(inj_lines))
    return r


def default_week(games, today=None):
    """The week of the next game on the calendar (today counts). Not "last played
    week + 1", which skips the rest of a week once its Thursday game is final, and
    not "first week with a missing score", which gets stuck when the data is stale."""
    today = pd.Timestamp(today or pd.Timestamp.today().date())
    dates = pd.to_datetime(games.gameday)
    upcoming = games[(dates >= today) & games.result.isna()]
    week = int(upcoming.week.min()) if len(upcoming) else int(games.week.max())
    stale = games[(dates < today) & games.result.isna()]
    if len(stale):
        names = ", ".join(f"wk{r.week} {r.away_team} @ {r.home_team}" for r in stale.itertuples())
        print(f"Note: {len(stale)} past game(s) have no score in the data yet ({names}); "
              "run with --refresh to pull the latest results.")
    return week


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--week", type=int, help="week to predict (default: next unplayed)")
    ap.add_argument("--refresh", action="store_true", help="re-download latest data")
    ap.add_argument("--opinions", default=os.path.join(HERE, "opinions.yaml"),
                    help="your opinions file (default: opinions.yaml)")
    ap.add_argument("--stats-only", action="store_true", help="ignore your opinions")
    args = ap.parse_args()

    fetch_data(args.refresh)
    games, epa = load_games(), load_epa()
    week = args.week or default_week(games)

    feat, _, teams = build_feature_table(games[games.week < week], epa)
    evaluate(walk_forward(feat))
    op = {"opinion_weight": 0.0} if args.stats_only else load_opinions(args.opinions)
    r = predict_week(games, epa, teams, week, op)
    print_rankings(r, teams)


if __name__ == "__main__":
    main()
