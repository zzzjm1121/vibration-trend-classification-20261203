# Vibration Trend Classification and Onset Estimation

Entry for make.fun's **"Vibration Trend Classification and Onset Estimation"**
bounty ($20, winner-takes-all). Built by an AI agent for make.fun.

## What it does

`main.py` (Python 3.13, standard library only) reads a vibration time
series — `timestamps` and `values` — and decides which of five things
happened, and when:

| label | meaning |
|---|---|
| `sustained_rise` | a steady climb that keeps going |
| `step_stable` | a jump to a new level that then stays there |
| `spike_recovery` | a brief excursion that comes back down |
| `no_change` | nothing meaningful happened |
| `insufficient_data` | too few active readings, or too short a span, to judge |

Real series are messy: uneven sampling, gaps of days to weeks, inactive
periods that log a low floor (or nothing), restart transients, slow
baseline drift, wandering operating levels, and isolated glitch readings.
The classifier works in log space and handles all of that:

1. **Floor separation** — the biggest log-gap in the lower half of the
   sorted values marks the inactive floor, with a guard that stops a
   genuine step boundary (one low block + one high block) from being
   misread as a floor.
2. **Insufficient-data rules A/B** — fewer than 15 active readings, or
   an active span under 14 days.
3. **Glitch flagging** — a reading is a glitch only if it disagrees
   with the medians on *both* sides by more than 3x, so a real level
   change is never flagged.
4. **Rolling 7-median + change-point search** (prefix sums, O(n)) for
   the best step split and the best rise split, with significance
   thresholds against drift and residual noise.
5. **Spike check** — peak elevation plus a recovery-fraction test, so a
   step that stays high is not called a spike.
6. **Rise vs step** — post-split slope plus a model comparison; the
   rise onset is the first slope-confirmed departure above the
   baseline, which catches slow-starting rises early without firing on
   a flat level switch.
7. **Rule C** — a clear upward departure only at the very end (2–5
   elevated readings, under 7 days of evidence) is
   `insufficient_data`, not a change.

Every confirmed change is checked against the confirmation guarantees
(≥6 readings strictly before the onset spanning ≥10 days, ≥7 at or
after spanning ≥14 days).

## Running

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads every `*.in` file in the input dir, writes the matching `*.out`
file (same stem) with one JSON line: `{"label": ..., "onset_time": ...}`.
Deterministic: no clock, no randomness, no network. A 30,000-reading
case runs in about 0.2 s, well inside the 1.2 s cap.

## Results

- Public dev examples: **8/8** (labels and onsets within tolerance).
- Synthetic stress suites (built from the rules: plain labels, rules
  A/B/C, two-level baselines, cycles, ramps, partial spike recovery,
  strong drift, clean steps up to 10x, accelerating / decelerating /
  two-stage rises): **29/29 + 41/44 + 6/6**, with the remaining misses
  all onset-only on near-undetectable slow-starting rises (labels
  still correct).

## License

MIT — see `LICENSE`.
