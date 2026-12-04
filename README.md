# Undervisited Radar — Rank the Next Roblox Breakout

A forecaster that reads one snapshot of Roblox game records and ranks the
under-25,000-visit games most likely to pass 100,000 visits within the
next 30 days.

## How it works

1. **De-spike.** One-day spikes are removed from each game's daily series
   (a day over 3x the series median, isolated from its neighbours). In the
   public practice snapshots no game with such a spike ever broke out —
   spikes fade within days.
2. **Score.** Each eligible game gets a breakout probability from a
   logistic model fitted on the 12 public practice snapshots. Signals:
   sustained log-linear growth over the whole 14 days and each half,
   the recent daily rate against the visits still needed to reach
   100,000, a 30-day exponential projection with decaying growth, the
   favorites share and session length (staying power), the noise around
   the growth trend, and how new the game is.
3. **Read the week.** The platform drift is measured on the established
   games (25,000+ visits). In a no-breakout week they drift down and
   almost no eligible game is growing — then the answer is the empty
   list, which is the only answer that scores on such a week.
4. **Pick the count.** The number of picks maximises the expected
   checker score under the fitted probabilities (about as many picks as
   the expected number of breakouts), so quiet weeks get a short list
   and viral weeks get 10. Wrong picks cost points, so unsure games are
   left out.

## Run it

```sh
python3 main.py /input/<id>.in /output/<id>.out
```

With no arguments it reads the single `*.in` file under `/input` and
writes `/output/<id>.out`. Python 3.13, standard library only, no
network, deterministic, well under 1 second per snapshot.

## Results on the public examples (bar 0.4)

| example | score | result |
| --- | --- | --- |
| ex1 (brief) | 1.0000 | pass |
| p01 (quiet) | 0.2346 | fail |
| p02 (quiet) | 0.2463 | fail |
| p03 (quiet) | 0.7654 | pass |
| p04 (normal) | 0.5531 | pass |
| p05 (normal) | 0.4852 | pass |
| p06 (normal) | 0.3981 | fail |
| p07 (viral) | 0.5677 | pass |
| p08 (viral) | 0.8669 | pass |
| p09 (viral) | 0.7116 | pass |
| p10 (no-breakout) | 1.0000 | pass |
| p11 (no-breakout) | 1.0000 | pass |
| p12 (no-breakout) | 1.0000 | pass |

10 of 13 pass at bar 0.4 (the three failing breakout weeks score 0.23–0.40,
so they pass at the 0.2 bar). Leave-one-snapshot-out cross-validation of
the same model gives 9 of 12 practice snapshots passing at 0.4. The misses
are mostly games that were flat at the snapshot and only started rising
inside the 30 days after it — nothing in the snapshot shows that.
