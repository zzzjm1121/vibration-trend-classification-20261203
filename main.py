#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Entry for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty. Reads one JSON line per case from MAKEFUN_INPUT_DIR (default
/input) and writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default
/output), with the same file stem.

A case is a time series of vibration amplitudes. The classifier must tell
apart five situations:

  sustained_rise   a steady climb that keeps going (a trend, not a bump)
  step_stable      a jump to a new level that then stays there
  spike_recovery   a brief excursion that comes back down
  no_change        nothing meaningful happened
  insufficient_data too few active readings, or too short a span, to judge

The series are messy in realistic ways: sampling is uneven, there are
gaps of days to weeks, inactive periods log a low floor (or nothing at
all), restarts leave a brief transient, the baseline drifts slowly and
wanders between operating levels, and isolated readings glitch far off
the true level. Everything below is built to survive that, in log space
(because a "2x jump" and a "2x drop" should be symmetric), with no
clock, no randomness and no network: the same input always gives the
same output bytes.

Pipeline
--------
1. Floor separation. Inactive logging sits at a low floor. The biggest
   gap between consecutive values in the lower half of the sorted log
   values marks the split -- but only if it is really a floor and not a
   step boundary. A step also splits the series into a low block and a
   high block, and calling that a floor would erase the whole pre-step
   half. So the split is accepted only when the level ratio is extreme
   (>12x, far above any plausible step) or the low readings are not one
   single time-contiguous block spanning >30% of the time span (a floor
   shows up as scattered singletons, or as blocks at the edges, or
   interleaved with active readings).
2. Insufficient-data rules A/B on the active readings (glitches still
   count as readings for the count and the span): fewer than 15 active
   readings, or an active span under 14 days.
3. Glitch flagging. A reading is a glitch only if it disagrees with the
   medians on BOTH sides by more than 3x. A genuine level change
   disagrees with one side only, so it is never flagged.
4. A rolling 7-median on the log values smooths the noise without
   smearing a step. Baseline E is the median of the first quarter of
   the smoothed series, L the median of the last quarter, sigma the
   MAD-based sigma of the first quarter.
5. Change-point search with prefix sums (O(n)): the best constant-then-
   constant split (a step) and the best constant-then-linear split (a
   rise), scored against a flat model and a whole-series drift model.
   A change needs a real improvement (>20%) and a real size (>0.15 in
   log, and >3x the residual sigma).
6. Spike first: the peak must clear max(log 1.6, 3x residual sigma) and
   the end level must have recovered a good fraction of the elevation
   (recovery fraction in log space > 0.4), so a step that stays high is
   not called a spike. The onset is the start of the elevated run that
   contains the peak, found by walking back from the peak.
7. Rise vs step: a rise needs a positive post-split slope in log space
   and the rise model to beat the step model by >0.03. Its onset is the
   first departure above E + 0.75*sigma (capped at half the total rise
   E to L, so a modest rise still has a reachable threshold) that is
   confirmed over the next ~10 smoothed readings: the next few readings
   must stay above E + sigma, the least-squares slope over the window
   must exceed 0.02 log/day, and the median of the last 3 readings of
   the window must be above E + 2*sigma. The low departure threshold
   catches a slow-starting rise early, while the slope test rejects a
   departure that is really a level switch -- it crosses the low
   threshold and stays high, so it passes the departure and end-level
   tests, but its slope over the next 10 readings is ~0 because the
   jump already happened, so the scan moves on instead of mistaking
   the jump for the start of the climb. The end-level test confirms
   the climb is real and sustained, not a brief excursion. With fewer
   than 3 readings left in the window, the median of the remaining
   readings above E + 2.5*sigma confirms instead; if no departure
   confirms, the onset falls back to the rise model's split point.
   A step's onset is its split time.
8. Rule C: if no change was confirmed, a clear upward departure only at
   the very end -- 2 to 5 elevated active readings, with the last active
   timestamp minus the midpoint between the last pre-departure active
   timestamp and the first elevated tail timestamp under 7 days -- is
   insufficient_data (a restart transient that decays, or a return to
   an earlier high regime, does not count). Otherwise no_change.

Every confirmed change is checked against the generator's own
guarantees: at least 6 readings strictly before the onset spanning at
least 10 days, and at least 7 readings at or after the onset spanning
at least 14 days. A change that fails that check is not confirmed.
"""

import json
import math
import os
import sys

# ---- small helpers -------------------------------------------------------

def median(values):
    """Median of a non-empty list (0.0 for an empty list)."""
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2:
        return vals[n // 2]
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def mad_sigma(values):
    """Robust sigma from the median absolute deviation."""
    m = median(values)
    return 1.4826 * median([abs(x - m) for x in values])


# ---- classifier ----------------------------------------------------------

def classify(timestamps, values):
    """Return (label, onset_time) for one series.

    label is one of sustained_rise, step_stable, spike_recovery,
    no_change, insufficient_data. onset_time is a timestamp from the
    series for the three change labels, else None.
    """
    n = len(timestamps)
    if n == 0:
        return ("insufficient_data", None)
    # The rules promise finite positive values; clamp defensively so a
    # zero or negative reading can never crash the log transform.
    logs = [math.log(v) if v > 0 else math.log(1e-12) for v in values]

    # ---- 1. floor separation -------------------------------------------
    # Largest log-gap in the lower half of the sorted log values.
    order = sorted(range(n), key=lambda i: logs[i])
    slogs = [logs[i] for i in order]
    best_gap, best_i = 0.0, -1
    for i in range(n // 2):
        gap = slogs[i + 1] - slogs[i]
        if gap > best_gap:
            best_gap, best_i = gap, i
    active = [True] * n
    if best_i >= 0 and best_gap >= math.log(1.4):
        lower = [values[order[j]] for j in range(best_i + 1)]
        upper = [values[order[j]] for j in range(best_i + 1, n)]
        if median(upper) > 3.5 * median(lower):
            thr = math.exp((slogs[best_i] + slogs[best_i + 1]) / 2.0)
            low_set = [v <= thr for v in values]
            ratio = median(upper) / median(lower)
            # Is the low cluster one single time-contiguous block?
            runs = 0
            low_span = 0.0
            run_start = None
            for i in range(n):
                if low_set[i] and run_start is None:
                    run_start = timestamps[i]
                    runs += 1
                if not low_set[i] and run_start is not None:
                    low_span = max(low_span, timestamps[i - 1] - run_start)
                    run_start = None
            if run_start is not None:
                low_span = max(low_span, timestamps[-1] - run_start)
            total_span = timestamps[-1] - timestamps[0]
            is_step_block = (
                runs == 1 and total_span > 0 and low_span > 0.30 * total_span
            )
            # A step boundary looks exactly like a floor split in value
            # space, so only accept the split for an extreme ratio or
            # for low readings that are not one big contiguous block.
            if ratio > 12.0 or not is_step_block:
                active = [not x for x in low_set]

    at = [timestamps[i] for i in range(n) if active[i]]
    av = [values[i] for i in range(n) if active[i]]
    n_active = len(at)

    # ---- 2. insufficient-data rules A and B ----------------------------
    # Glitches count as readings here (the rules say so); they are only
    # excluded from level estimation later.
    if n_active < 15:
        return ("insufficient_data", None)
    if at[-1] - at[0] < 14:
        return ("insufficient_data", None)

    # ---- 3. glitch flagging ---------------------------------------------
    # A reading is a glitch only if it disagrees with the medians on
    # BOTH sides by more than 3x. A genuine change disagrees with one
    # side only, so it survives; an isolated spike is removed from the
    # level estimates but still counts as a reading above.
    la = [math.log(v) if v > 0 else math.log(1e-12) for v in av]
    glitch = [False] * n_active
    for i in range(n_active):
        left = [la[j] for j in (i - 2, i - 1) if 0 <= j < n_active]
        right = [la[j] for j in (i + 1, i + 2) if 0 <= j < n_active]
        if left and right:
            if (abs(la[i] - median(left)) > math.log(3.0)
                    and abs(la[i] - median(right)) > math.log(3.0)):
                glitch[i] = True
        elif left:
            if abs(la[i] - median(left)) > math.log(3.0):
                glitch[i] = True
        elif right:
            if abs(la[i] - median(right)) > math.log(3.0):
                glitch[i] = True

    ct = [at[i] for i in range(n_active) if not glitch[i]]
    cv = [la[i] for i in range(n_active) if not glitch[i]]
    m = len(ct)
    if m < 15:
        return ("insufficient_data", None)

    # ---- 4. rolling median + baseline stats ------------------------------
    width = 7
    half = width // 2
    s = []
    for i in range(m):
        lo = max(0, i - half)
        hi = min(m, i + half + 1)
        s.append(median(cv[lo:hi]))
    kq = max(10, m // 4)
    e_log = median(s[:kq])
    sigma = max(mad_sigma(cv[:kq]), 0.03)
    l_log = median(s[-kq:])

    # ---- 5. change-point search (prefix sums, O(n)) ----------------------
    p1 = [0.0] * (m + 1)
    p2 = [0.0] * (m + 1)
    pt = [0.0] * (m + 1)
    pts = [0.0] * (m + 1)
    pt2 = [0.0] * (m + 1)
    for i in range(m):
        p1[i + 1] = p1[i] + s[i]
        p2[i + 1] = p2[i] + s[i] * s[i]
        pt[i + 1] = pt[i] + ct[i]
        pts[i + 1] = pts[i] + ct[i] * s[i]
        pt2[i + 1] = pt2[i] + ct[i] * ct[i]

    def sse_const(a, b):
        ln = b - a
        if ln <= 0:
            return 0.0
        s1 = p1[b] - p1[a]
        s2 = p2[b] - p2[a]
        return max(0.0, s2 - s1 * s1 / ln)

    def sse_lin(a, b):
        ln = b - a
        if ln <= 1:
            return 0.0
        s1 = p1[b] - p1[a]
        s2 = p2[b] - p2[a]
        t1 = pt[b] - pt[a]
        t2 = pt2[b] - pt2[a]
        ts_ = pts[b] - pts[a]
        den = ln * t2 - t1 * t1
        if den <= 1e-12:
            return sse_const(a, b)
        beta = (ln * ts_ - t1 * s1) / den
        alpha = (s1 - beta * t1) / ln
        return max(0.0, s2 - alpha * s1 - beta * ts_)

    sse0 = sse_const(0, m)
    sse_drift = sse_lin(0, m)
    best_step = (float("inf"), None)
    for c in range(6, m - 6):
        val = sse_const(0, c) + sse_const(c, m)
        if val < best_step[0]:
            best_step = (val, c)
    best_rise = (float("inf"), None)
    for c in range(6, m - 6):
        val = sse_const(0, c) + sse_lin(c, m)
        if val < best_rise[0]:
            best_rise = (val, c)
    resid = math.sqrt(best_step[0] / max(1, m - 2))

    peak_idx = max(range(m), key=lambda i: s[i])
    peak = s[peak_idx]

    def post_ok(onset_idx):
        """The generator's confirmation guarantees for a change."""
        pre = [i for i in range(m) if ct[i] < ct[onset_idx]]
        post = [i for i in range(m) if ct[i] >= ct[onset_idx]]
        if len(pre) < 6 or len(post) < 7:
            return False
        if len(pre) > 1 and ct[pre[-1]] - ct[pre[0]] < 10:
            return False
        if len(post) > 1 and ct[post[-1]] - ct[post[0]] < 14:
            return False
        return True

    # ---- 6. spike check ---------------------------------------------------
    spike_thr = max(math.log(1.6), 3 * resid)
    # Recovery as the fraction of the (log) elevation that came back by
    # the end: a spike that peaked at 3x and recovered to 1.35x has
    # fraction ~0.66; a step that stayed high has fraction ~0.
    rec_frac = (peak - l_log) / (peak - e_log) if peak > e_log else 0.0
    if peak - e_log > spike_thr and rec_frac > 0.4 and math.exp(l_log - e_log) < 1.8:
        thr2 = e_log + 0.3 * (peak - e_log)
        # Start of the elevated run that CONTAINS the peak: walk back
        # from the peak while the smoothed series stays above thr2.
        # (The first crossing overall can be an early noise fluctuation.)
        up = peak_idx
        while up > 0 and s[up - 1] > thr2:
            up -= 1
        if post_ok(up):
            return ("spike_recovery", ct[up])

    # ---- 7. step / rise ---------------------------------------------------
    base = min(sse0, sse_drift)
    imp_step = (base - best_step[0]) / base if base > 0 else 0.0
    imp_rise = (base - best_rise[0]) / base if base > 0 else 0.0
    c_step = best_step[1]
    c_rise = best_rise[1]
    lev1 = median(s[:c_step])
    lev2 = median(s[c_step:])
    step_size = abs(lev2 - lev1)
    if max(imp_step, imp_rise) > 0.20 and step_size > max(0.15, 3 * resid):
        post = s[c_step:]
        if len(post) >= 6:
            a = median(post[:max(1, len(post) // 3)])
            b = median(post[-max(1, len(post) // 3):])
            slope_log = b - a
        else:
            slope_log = 0.0
        if slope_log > 0.10 and imp_rise > imp_step + 0.03:
            # Rise: onset is the first departure above E + 0.75*sigma
            # confirmed by a positive slope over the next ~10 smoothed
            # readings and by those readings ending well above the
            # baseline. A low threshold catches slow-starting rises
            # early; the slope confirmation rejects a flat level
            # switch, which crosses a low threshold but does not keep
            # climbing.
            thr_dep = e_log + min(0.75 * sigma, 0.5 * (l_log - e_log))
            onset_idx = None
            for i in range(m):
                if s[i] > thr_dep:
                    nxt = s[i + 1:i + 4]
                    if len(nxt) >= 1 and all(x > e_log + sigma for x in nxt):
                        w = min(10, m - i)
                        if w >= 3:
                            xs = ct[i:i + w]
                            ys = s[i:i + w]
                            mx = sum(xs) / w
                            my = sum(ys) / w
                            num = sum((x - mx) * (y - my)
                                      for x, y in zip(xs, ys))
                            den = sum((x - mx) ** 2 for x in xs)
                            slope10 = num / den if den > 0 else 0.0
                            if (slope10 > 0.02
                                    and median(s[i + w - 3:i + w])
                                    > e_log + 2.0 * sigma):
                                onset_idx = i
                                break
                        elif median(s[i:i + 10]) > e_log + 2.5 * sigma:
                            onset_idx = i
                            break
            if onset_idx is None:
                onset_idx = c_rise
            if post_ok(onset_idx):
                return ("sustained_rise", ct[onset_idx])
            if post_ok(c_rise):
                return ("sustained_rise", ct[c_rise])
        if post_ok(c_step):
            return ("step_stable", ct[c_step])

    # ---- 8. rule C: tail-only departure -----------------------------------
    # A clear upward departure only at the very end, with 2 to 5 elevated
    # active readings, and the last active timestamp minus the midpoint
    # between the last pre-departure active timestamp and the first
    # elevated tail timestamp under 7 days, is insufficient_data -- the
    # series is not long enough after the departure to judge it. A
    # restart transient that decays, or a return to an earlier high
    # regime, does not count.
    tail_thr = e_log + 3 * sigma
    tail = 0
    for i in range(m - 1, -1, -1):
        if cv[i] > tail_thr:
            tail += 1
        else:
            break
    if 2 <= tail <= 5:
        first_tail = m - tail
        if first_tail >= 1:
            # Time math on the FULL active timestamps (glitches included).
            ft = ct[first_tail]
            prev_active = [t for t in at if t < ft]
            last_pre = prev_active[-1] if prev_active else None
            if last_pre is not None:
                mid = 0.5 * (last_pre + ft)
                if at[-1] - mid < 7:
                    tail_level = median(cv[first_tail:])
                    decaying = cv[-1] < cv[first_tail] - 0.2
                    earlier_high = False
                    for j in range(0, max(0, first_tail - 5)):
                        if median(cv[j:j + 5]) > tail_level - 0.1:
                            earlier_high = True
                            break
                    if not decaying and not earlier_high:
                        return ("insufficient_data", None)

    return ("no_change", None)


# ---- I/O -----------------------------------------------------------------

def solve_case(payload):
    """Classify one parsed .in payload, never raising."""
    try:
        timestamps = payload["timestamps"]
        values = payload["values"]
        if not isinstance(timestamps, list) or not isinstance(values, list):
            return ("insufficient_data", None)
        if len(timestamps) != len(values) or len(timestamps) == 0:
            return ("insufficient_data", None)
        label, onset = classify(timestamps, values)
        if onset is not None:
            # The contract requires the onset inside the input time range.
            lo = min(timestamps)
            hi = max(timestamps)
            onset = min(max(onset, lo), hi)
        return (label, onset)
    except Exception:
        return ("insufficient_data", None)


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        return 0
    os.makedirs(output_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(input_dir, name)
        out_path = os.path.join(output_dir, stem + ".out")
        label, onset = "insufficient_data", None
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                payload = json.loads(fh.read())
            label, onset = solve_case(payload)
        except Exception:
            label, onset = "insufficient_data", None
        line = json.dumps({"label": label, "onset_time": onset},
                          separators=(",", ":"))
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
