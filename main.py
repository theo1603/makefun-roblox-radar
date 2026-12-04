#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON ({"snapshot_date": ..., "games": [...]}) from the
input file and writes {"ranked": [...]} with at most 10 eligible game ids
(visits < 25,000), likeliest first, or an empty list when the week looks
like a no-breakout week.

Method, fitted on the 12 public practice snapshots:
  * One-day spikes are removed from each game's daily series (a day more
    than 3x the series median, isolated from its neighbours, is a spike
    that fades within days; no spiked game ever broke out in practice).
  * Each eligible game gets a breakout probability from a logistic model
    over sustained-growth signals: log-linear growth slopes over the
    whole 14 days and over each half, the recent daily rate vs the visits
    still needed to reach 100k, a 30-day exponential projection, the
    favorites share and session length (staying power), the noise around
    the growth trend, and how new the game is. Session length is capped
    at 25 minutes and the favorites share at 0.10: uncapped, extreme
    outliers (a 49.8-minute session, a 0.17 favorites share) dominated
    the score and pushed real growers down the ranking.
  * The week kind is read off the established games (visits >= 25,000):
    in a no-breakout week their daily visits drift down (drift < 0.90)
    and few eligible games are growing at all; then the answer is [].
  * Otherwise the pick count is chosen to maximise the expected checker
    score under the fitted probabilities (about as many picks as the
    expected number of breakouts), so quiet weeks get 2-4 picks and
    viral weeks get 10.

Deterministic (no randomness) and stdlib only. Fast: well under 1s for
a 340-game snapshot.
"""

import json
import math
import os
import statistics
import sys

# --- fitted logistic model (trained on the 12 public practice snapshots) ---
# Features, in order:
#   logR, f7, f_early, f_all, f7-f_early, log(R/need), log(proj/need),
#   fav, sess, log(ndays), drift_est, log(last/R), noise, log(R/medR),
#   log(visits), new*logR, est*f7, new*fav
WEIGHTS = [
    0.3469, 0.0131, 0.3028, 0.5293, -0.3403, 0.3132, 0.3608,
    0.4235, 0.3280, -0.3135, 0.4370, 0.3355, -0.4200, 0.2269,
    0.1982, 0.0544, 0.2259, 0.0475,
]
BIAS = -5.139192088883016
MU = [
    4.6832, 0.0114, 0.0053, 0.0138, 0.0052, -3.3934, 0.1262,
    0.0508, 0.4470, 2.3474, 1.0454, -0.1225, 0.2221, -0.1350,
    8.0603, 0.7401, 0.0092, 0.0066,
]
SD = [
    1.5189, 0.1112, 0.0757, 0.0913, 0.1405, 1.5921, 1.9249,
    0.0256, 0.2217, 0.6201, 0.1903, 0.7311, 0.1753, 1.5637,
    1.3150, 1.9726, 0.0982, 0.0206,
]

# No-breakout gate: established-games drift below this, with few eligible
# games growing at all, means a week where nothing broke out.
GATE_DRIFT = 0.90
GATE_FRAC_GROW = 0.25

F_CAP = 1.18
DECAY = 0.95


def despike(d):
    """Remove isolated one-day spikes from a daily-visits series.

    A day counts as a spike when it is over 3x the median of the nonzero
    days and both neighbours (when they exist) are under half its value.
    Up to three spikes are removed; removed days become 0.
    """
    d = list(d)
    for _ in range(3):
        nz = [v for v in d if v > 0]
        if not nz:
            return d
        med = statistics.median(nz)
        if med <= 0:
            return d
        worst = max(range(len(d)), key=lambda i: d[i])
        if d[worst] > 3 * med:
            neigh = [d[i] for i in (worst - 1, worst + 1) if 0 <= i < len(d)]
            if not neigh or max(neigh) < 0.5 * d[worst]:
                d[worst] = 0
                continue
        break
    return d


def log_slope(days):
    """Per-day log growth rate from a least-squares fit on nonzero days."""
    nz = [(i, v) for i, v in enumerate(days) if v > 0]
    if len(nz) < 2:
        return 0.0
    xs = [i for i, _ in nz]
    ys = [math.log(v) for _, v in nz]
    n = len(xs)
    xm = sum(xs) / n
    ym = sum(ys) / n
    den = sum((x - xm) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den


def sigmoid(z):
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def score_game(g, ds, drift_est, med_r):
    """Breakout probability for one eligible game (ds = despiked series)."""
    nz = [v for v in ds if v > 0]
    if not nz:
        return 0.0
    visits = g["visits"]
    recent = statistics.median(nz[-3:])
    need = (100000 - visits) / 30.0
    f7 = log_slope(ds[-7:])
    f_early = log_slope(ds[:7])
    f_all = log_slope(ds)
    # noise around the log-linear trend
    xs = [i for i, v in enumerate(ds) if v > 0]
    ys = [math.log(v) for v in ds if v > 0]
    if len(xs) >= 3:
        n = len(xs)
        xm = sum(xs) / n
        ym = sum(ys) / n
        den = sum((x - xm) ** 2 for x in xs)
        sl = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den if den else 0.0
        ic = ym - sl * xm
        noise = math.sqrt(
            sum((y - (ic + sl * x)) ** 2 for x, y in zip(xs, ys)) / len(xs)
        )
    else:
        noise = 0.5
    # 30-day exponential projection with decaying growth
    f = min(max(math.exp(f7), 0.85), F_CAP)
    daily = recent
    gfac = f
    gain = 0.0
    for _ in range(30):
        daily *= gfac
        gain += daily
        gfac = 1.0 + (gfac - 1.0) * DECAY
    proj_ratio = gain / need if need > 0 else 0.0
    nd = len(nz)
    is_new = 1.0 if nd <= 4 else 0.0
    is_est = 1.0 if nd >= 5 else 0.0
    fav = g["favorites"] / visits if visits else 0.0
    # Caps fitted on the practice snapshots: extreme session lengths
    # (49.8 min) and favorite shares (0.17) are outliers that otherwise
    # dominate the score and push real growers down the ranking.
    fav_c = min(fav, 0.10)
    sess_c = min(g["avg_session_min"], 25.0) / 30.0
    f7c = max(-0.2, min(0.35, f7))
    x = [
        math.log(recent + 1.0),
        f7c,
        max(-0.2, min(0.35, f_early)),
        max(-0.2, min(0.35, f_all)),
        f7 - f_early,
        math.log(max(recent, 1.0) / need) if need > 0 else 0.0,
        math.log(max(proj_ratio, 0.01)),
        fav_c,
        sess_c,
        math.log(nd),
        drift_est,
        math.log(max(ds[-1], 1.0) / max(recent, 1.0)),
        noise,
        math.log(max(recent, 1.0) / max(med_r, 1.0)),
        math.log(visits + 1.0),
        is_new * math.log(recent + 1.0),
        is_est * f7c,
        is_new * fav,
    ]
    z = BIAS + sum(w * (xj - m) / s for w, xj, m, s in zip(WEIGHTS, x, MU, SD))
    return sigmoid(z)


def rank_games(snap):
    """Return (probabilities desc [(p, id)], drift_est, frac_grow)."""
    games = snap["games"]
    series = {g["id"]: despike(g["daily_visits"]) for g in games}
    n_days = len(games[0]["daily_visits"]) if games else 0

    # Platform drift from the established games (visits >= 25,000): their
    # last-3-days mean over their first-7-days mean, on despiked series.
    est = [g for g in games if g["visits"] >= 25000]
    if est and n_days >= 7:
        first = sum(sum(series[g["id"]][i] for g in est) for i in range(7)) / 7.0
        last = sum(sum(series[g["id"]][i] for g in est) for i in range(-3, 0)) / 3.0
        drift_est = last / first if first > 0 else 1.0
    else:
        drift_est = 1.0

    elig = [g for g in games if g["visits"] < 25000]
    recent_rates = []
    for g in elig:
        nz = [v for v in series[g["id"]] if v > 0]
        if nz:
            recent_rates.append(statistics.median(nz[-3:]))
    med_r = statistics.median(recent_rates) if recent_rates else 1.0

    # Fraction of eligible games with real recent growth (week-strength).
    grown = 0
    counted = 0
    for g in elig:
        ds = series[g["id"]]
        if sum(1 for v in ds if v > 0) >= 5:
            counted += 1
            if log_slope(ds[-7:]) > 0.03:
                grown += 1
    frac_grow = grown / counted if counted else 0.0

    scored = []
    for g in elig:
        p = score_game(g, series[g["id"]], drift_est, med_r)
        scored.append((p, g["id"]))
    # Deterministic order: probability desc, id asc as tie-break.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return scored, drift_est, frac_grow


def w_rank(i):
    return 1.0 / math.log2(i + 1)


def choose_picks(scored):
    """Pick count maximising the plug-in expected checker score."""
    ps = [p for p, _ in scored]
    ebo = int(round(sum(ps)))
    best_k, best_ev = 0, -1.0
    for k in range(0, min(10, len(ps)) + 1):
        if k == 0:
            ev = 0.0
        else:
            earned = sum(ps[i] * w_rank(i + 1) for i in range(k))
            m = min(max(k, ebo), 10)
            denom = sum(w_rank(i + 1) for i in range(m))
            ev = earned / denom if denom > 0 else 0.0
        if ev > best_ev:
            best_ev, best_k = ev, k
    return [gid for _, gid in scored[:best_k]]


def find_io():
    """Resolve (input_path, output_path).

    The grader mounts one case at /input/<id>.in and expects
    /output/<id>.out. Explicit argv paths win; otherwise the single
    *.in file under /input (or ./input when testing locally) is used.
    """
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    for base in ("/input", "input"):
        try:
            names = sorted(n for n in os.listdir(base) if n.endswith(".in"))
        except OSError:
            continue
        if names:
            case = names[0][:-3]
            out_dir = "/output" if base == "/input" else "output"
            if len(sys.argv) >= 2:
                return sys.argv[1], os.path.join(out_dir, case + ".out")
            return os.path.join(base, names[0]), os.path.join(out_dir, case + ".out")
    if len(sys.argv) >= 2:
        return sys.argv[1], "output.out"
    raise SystemExit("no input file found (expected /input/<id>.in)")


def main():
    in_path, out_path = find_io()
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    scored, drift_est, frac_grow = rank_games(snap)
    if drift_est < GATE_DRIFT and frac_grow <= GATE_FRAC_GROW:
        ranked = []  # no-breakout week: only the empty list scores
    else:
        ranked = choose_picks(scored)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
