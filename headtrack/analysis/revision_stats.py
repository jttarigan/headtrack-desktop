"""Statistics added for the ACS revision 1 (headtrack/paper/revision/PLAN_R1.md).

Called by paper_results.py; every function works on the (spec, result, series)
triples that paper_results.load() returns, so the submitted numbers stay as
they were and these come on top:

- agreement per session, pooled with a block-bootstrap 95 % CI (blocks =
  protocol steps, resampled within each session), on each tracker's own
  samples and on the samples where every tracker and the reference report
  (R1.4, R1.5), with the headphones' yaw also not detrended (R1.6);
- coverage: share of reference-valid time in which each tracker has a pose;
- latency from one lag per impulsive step, CI by bootstrap over steps (R1.4, X1);
- drift slope CI by bootstrap over still periods (R1.4, S5);
- camera capture-to-delivery delay over time within each session (W3);
- angle scale of each tracker against the reference from pairs of held poses,
  CI by bootstrap over holds (R1.1);
- sensitivity of agreement to fitting the frame alignment on the calibration
  steps only (R1.7).

Samples on the 10 ms grid are autocorrelated, so no statistic here treats them
as independent: every interval resamples whole blocks (steps, still periods,
holds), stratified by session.
"""

import numpy as np

import htlib as h

N_BOOT = 2000
SEED = 20261208
CORE_TRACKERS = ("airpods", "mediapipe", "vision")


def _ci(boot):
    boot = np.asarray(boot, dtype=float)
    boot = boot[np.isfinite(boot)]
    if len(boot) < 100:
        return None, None
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def blocks_of(step):
    """Block id per sample: the protocol step, with samples between steps given
    to the step before them (0 before the first step)."""
    return np.maximum.accumulate(np.asarray(step, dtype=int))


def pooled_mae_ci(parts, n_boot=N_BOOT, seed=SEED):
    """parts: list (one per session) of (abs_error, block_id) arrays. Pooled mean
    absolute error and a 95 % CI that resamples blocks with replacement within
    each session. Returns dict or None."""
    sums, cnts = [], []
    for a, b in parts:
        ok = np.isfinite(a)
        a, b = a[ok], b[ok]
        if not len(a):
            continue
        ids, inv = np.unique(b, return_inverse=True)
        sums.append(np.bincount(inv, weights=a, minlength=len(ids)))
        cnts.append(np.bincount(inv, minlength=len(ids)).astype(float))
    if not sums:
        return None
    est = sum(s.sum() for s in sums) / sum(c.sum() for c in cnts)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for k in range(n_boot):
        S = C = 0.0
        for s, c in zip(sums, cnts):
            i = rng.integers(0, len(s), len(s))
            S += s[i].sum()
            C += c[i].sum()
        boot[k] = S / C
    lo, hi = _ci(boot)
    return {"mae": float(est), "ci_low": lo, "ci_high": hi, "n_samples": int(sum(c.sum() for c in cnts)),
            "n_blocks": int(sum(len(s) for s in sums)), "n_sessions": len(sums)}


def _errors(ser, name, detrend):
    """Tracker minus reference (deg, [n, 3]) on the grid; headphones' yaw
    detrended per session when asked (as in the submitted Table 2)."""
    t, ref, trk = ser["t"], ser["reference"], ser[name]
    ok = np.all(np.isfinite(ref), 1) & np.all(np.isfinite(trk), 1)
    e = h.wrap_deg(trk - ref)
    if detrend and name.startswith("airpods"):
        m = ok & np.isfinite(e[:, 0])
        if m.sum() >= 50:
            k, c = np.polyfit(t[m], e[m, 0], 1)
            e[:, 0] = e[:, 0] - (k * t + c)
    return e, ok


def common_mask(ser, names=CORE_TRACKERS):
    """Samples where the reference and every named tracker have a pose."""
    m = np.all(np.isfinite(ser["reference"]), 1)
    for n in names:
        if n not in ser:
            return np.zeros(len(m), dtype=bool)
        m &= np.all(np.isfinite(ser[n]), 1)
    return m


def agreement(core, name, subset="own", detrend=True):
    """Per-axis MAE for one tracker: per session, median and range over
    sessions, and pooled with a block-bootstrap CI; plus bias and limits of
    agreement on the pooled samples (descriptive). subset: 'own' (every sample
    where this tracker and the reference report, as submitted) or 'common'."""
    out = {}
    for state in ("still", "moving"):
        out[state] = {}
        per_axis = {ax: {"parts": [], "per_session": {}, "pooled": []} for ax in ("yaw", "pitch", "roll")}
        for s, r, ser in core:
            if name not in ser:
                continue
            e, ok = _errors(ser, name, detrend)
            if subset == "common":
                ok = ok & common_mask(ser)
            m = ok & (ser["still"] if state == "still" else ~ser["still"])
            blk = blocks_of(ser["step"])
            for i, ax in enumerate(("yaw", "pitch", "roll")):
                a = np.abs(e[m, i])
                per_axis[ax]["parts"].append((a, blk[m]))
                per_axis[ax]["per_session"][s["label"]] = float(a.mean()) if len(a) else None
                per_axis[ax]["pooled"].append(e[m, i])
        for ax, d in per_axis.items():
            ps = [v for v in d["per_session"].values() if v is not None]
            pooled = np.concatenate(d["pooled"]) if d["pooled"] else np.array([])
            ba = None
            if len(pooled) >= 10:
                b, sd = float(pooled.mean()), float(pooled.std(ddof=1))
                ba = {"bias": b, "loa_low": b - 1.96 * sd, "loa_high": b + 1.96 * sd}
            out[state][ax] = {"pooled": pooled_mae_ci(d["parts"]), "bland_altman": ba,
                              "per_session": d["per_session"],
                              "session_median": float(np.median(ps)) if ps else None,
                              "session_min": float(np.min(ps)) if ps else None,
                              "session_max": float(np.max(ps)) if ps else None}
    return out


def coverage(core, name):
    """Share of reference-valid time (still, moving, all) in which the tracker
    has a pose, pooled over sessions and per session; and the share left in
    the common subset."""
    out = {}
    for state in ("all", "still", "moving"):
        num = den = numc = 0
        per = {}
        for s, r, ser in core:
            if name not in ser:
                continue
            ref_ok = np.all(np.isfinite(ser["reference"]), 1)
            sel = ref_ok if state == "all" else ref_ok & (ser["still"] if state == "still" else ~ser["still"])
            has = sel & np.all(np.isfinite(ser[name]), 1)
            com = sel & common_mask(ser)
            num, den, numc = num + has.sum(), den + sel.sum(), numc + com.sum()
            per[s["label"]] = float(has.sum() / sel.sum()) if sel.sum() else None
        out[state] = {"share": float(num / den) if den else None, "common_share": float(numc / den) if den else None,
                      "per_session": per}
    return out


LAG_SEARCH_MS = (-50.0, 1e3 * h.STEP_LAG_MAX_S)  # estimate_lag's lag_min and the per-step lag_max


def latency_steps(lat, name, min_corr=0.5):
    """One lag per impulsive step (htlib 'impulsive_steps'), kept when its peak
    correlation is at least min_corr and the peak is not at the edge of the search. Median over all steps with a CI from
    resampling steps within sessions; per-session medians; motion-to-data with
    the impulsive lag (htlib 'motion_to_data_impulsive') per session."""
    lags, per, m2d, dropped = [], {}, {}, 0
    for s, r, _ in lat:
        tr = r["trackers"].get(name)
        if not tr or not tr.get("latency_ms"):
            continue
        L = tr["latency_ms"]
        v = [x["lag_ms"] for x in L.get("impulsive_steps") or []
             if x["lag_ms"] is not None and x["corr"] is not None and x["corr"] >= min_corr
             and LAG_SEARCH_MS[0] + 1.0 < x["lag_ms"] < LAG_SEARCH_MS[1] - 1.0]  # a peak at the search edge is no estimate
        dropped += len(L.get("impulsive_steps") or []) - len(v)
        if v:
            lags.append(np.array(v))
            per[s["label"]] = {"median_ms": float(np.median(v)), "steps": len(v)}
        mi = L.get("motion_to_data_impulsive")
        if mi:
            m2d[s["label"]] = {"median_ms": mi["median"], "p95_ms": mi["p95"]}
    if not lags:
        return None
    allv = np.concatenate(lags)
    rng = np.random.default_rng(SEED)
    boot = [np.median(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in lags])) for _ in range(N_BOOT)]
    lo, hi = _ci(boot)
    sm = [p["median_ms"] for p in per.values()]
    mm = [v["median_ms"] for v in m2d.values() if v["median_ms"] is not None]
    mp = [v["p95_ms"] for v in m2d.values() if v["p95_ms"] is not None]
    return {"step_lag_median_ms": float(np.median(allv)), "step_lag_ci_ms": [lo, hi], "steps": int(len(allv)),
            "steps_dropped": int(dropped), "min_corr": min_corr, "per_session": per,
            "session_median_range_ms": [float(min(sm)), float(max(sm))],
            "motion_to_data_impulsive": {"per_session": m2d,
                                         "median_of_sessions_ms": float(np.median(mm)) if mm else None,
                                         "range_ms": [float(min(mm)), float(max(mm))] if mm else None,
                                         "p95_median_of_sessions_ms": float(np.median(mp)) if mp else None}}


def drift_ci(r, ser, name="airpods"):
    """Yaw drift slope (deg/min) as htlib fits it (still periods before the
    first heading jump), with a CI from resampling still periods."""
    if name not in ser:
        return None
    t = ser["t"]
    e = h.wrap_deg(ser[name][:, 0] - ser["reference"][:, 0])
    jumps = r.get("heading_jumps") or []
    before = t < (jumps[0]["t_s"] - 1.0) if jumps else np.ones(len(t), bool)
    use = np.isfinite(e) & ser["still"] & before
    if use.sum() * h.ALIGN_DT < 10:
        return None
    # still periods = runs of the still mask; each is one resampling unit
    m = np.concatenate([[False], ser["still"], [False]]).astype(int)
    d = np.diff(m)
    groups = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        idx = np.arange(a, b)
        idx = idx[use[idx]]
        if len(idx):
            groups.append(idx)
    if len(groups) < 5:
        return None
    x, y = t / 60.0, e
    allidx = np.concatenate(groups)
    slope = float(np.polyfit(x[allidx], y[allidx], 1)[0])
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if np.ptp(x[pick]) > 0:
            boot.append(np.polyfit(x[pick], y[pick], 1)[0])
    lo, hi = _ci(boot)
    return {"deg_per_min": slope, "ci_low": lo, "ci_high": hi, "periods": len(groups)}


def camera_delay(path, minute_s=60.0):
    """Capture (pts) to delivery of the camera frames, from camera.csv, on the
    Mac clock: session median and 5-95 %, per-minute medians, and the frame
    interval. The same frames feed Apple Vision and MediaPipe."""
    s = h.Session(path)
    c = s.camera
    if c is None or not c.n:
        return None
    pts = np.asarray(c["pts_ns"], dtype=np.int64)
    dl = (np.asarray(c["delivered_ns"], dtype=np.int64) - pts) / 1e6
    t = (pts - pts[0]) / 1e9
    per_min = []
    for a in np.arange(0, t[-1], minute_s):
        m = (t >= a) & (t < a + minute_s)
        if m.sum() >= 0.5 * minute_s * 10:  # at least a third of a minute of 30 fps frames
            per_min.append(float(np.median(dl[m])))
    fi = np.diff(pts) / 1e6
    return {"median_ms": float(np.median(dl)), "p5_ms": float(np.percentile(dl, 5)), "p95_ms": float(np.percentile(dl, 95)),
            "per_minute_median_ms": per_min,
            "per_minute_range_ms": [min(per_min), max(per_min)] if per_min else None,
            "frame_interval_ms": {"median": float(np.median(fi)), "p1": float(np.percentile(fi, 1)),
                                  "p99": float(np.percentile(fi, 99))},
            "frames": int(len(dl)), "minutes": float(t[-1] / 60.0)}


def _holds(ser, names, min_samples=30):
    """Held poses: one (yaw, pitch, roll)-median quaternion per still period and
    source, as in headtrack/notes/pair_scale_2026-10-17.py."""
    t, still = ser["t"], ser["still"]
    out = []
    for a, b in h.runs(still, t, h.STILL_MIN_S):
        m = (t >= a) & (t <= b)
        hq = {}
        for n in names:
            ang = ser[n][m]
            ok = np.all(np.isfinite(ang), 1)
            if ok.sum() >= min_samples:
                y, p, r = (np.median(ang[ok, i]) / h.DEG for i in range(3))
                hq[n] = h.quat_from_euler_yxz(y, p, r)
        if "reference" in hq:
            out.append({"t": (a + b) / 2, "q": hq, "yaw": float(np.median(ser["reference"][m, 0])),
                        "pitch": float(np.median(ser["reference"][m, 1]))})
    return out


PAIR_MAX_GAP_S = 20.0  # pairs of holds at most 20 s apart, so headphone drift between them stays under ~2 deg


def _pairs(H, name, min_deg=5.0, max_gap_s=PAIR_MAX_GAP_S):
    rows = []
    for i in range(len(H)):
        for j in range(i + 1, len(H)):
            if name not in H[i]["q"] or name not in H[j]["q"] or H[j]["t"] - H[i]["t"] > max_gap_s:
                continue
            ar = h.qangle(H[i]["q"]["reference"], H[j]["q"]["reference"]) * h.DEG
            if ar < min_deg:
                continue
            at = h.qangle(H[i]["q"][name], H[j]["q"][name]) * h.DEG
            rows.append((i, j, ar, at, abs(H[i]["yaw"] - H[j]["yaw"]), abs(H[i]["pitch"] - H[j]["pitch"])))
    return np.array(rows) if rows else np.zeros((0, 6))


def pair_scale(core, names=CORE_TRACKERS, n_boot=N_BOOT):
    """Gain of each tracker's angles against the reference's, from pairs of
    held poses (angle between two holds, slope through zero; 1.07 = the
    tracker reports turns 7 % larger than the reference). Independent of every
    frame, the alignment and the neutral pose. CI: resample holds with
    replacement within each session and rebuild the pairs."""
    H = {}
    for s, r, ser in core:
        H[s["label"]] = _holds(ser, ["reference"] + [n for n in names if n in ser])
    out = {"holds": {k: len(v) for k, v in H.items()}, "max_gap_s": PAIR_MAX_GAP_S}
    rng = np.random.default_rng(SEED)
    for n in names:
        P = {k: _pairs(v, n) for k, v in H.items()}
        res = {}
        for label, sel in (("all", lambda R: np.ones(len(R), bool)), ("yaw_pairs", lambda R: R[:, 4] > 2 * R[:, 5]),
                           ("pitch_pairs", lambda R: R[:, 5] > 2 * R[:, 4])):
            parts = {k: R[sel(R)] for k, R in P.items() if len(R)}
            X = np.concatenate([R[:, 2] for R in parts.values()]) if parts else np.array([])
            if len(X) < 5:
                res[label] = None
                continue
            Y = np.concatenate([R[:, 3] for R in parts.values()])
            g = float(np.sum(X * Y) / np.sum(X * X))
            boot = []
            for _ in range(n_boot):
                sx = sy = 0.0
                for k, R in parts.items():
                    nh = len(H[k])
                    cnt = np.bincount(rng.integers(0, nh, nh), minlength=nh)  # times each hold is drawn
                    w = cnt[R[:, 0].astype(int)] * cnt[R[:, 1].astype(int)]  # pair drawn once per draw of each end
                    sx += np.sum(w * R[:, 2] ** 2)
                    sy += np.sum(w * R[:, 2] * R[:, 3])
                if sx > 0:
                    boot.append(sy / sx)
            lo, hi = _ci(boot)
            res[label] = {"gain": g, "ci_low": lo, "ci_high": hi, "pairs": int(len(X)), "max_deg": float(X.max())}
        out[n] = res
    return out


def piecewise_drift(r, ser, name="airpods", step_s=10.0, min_seg_s=60.0):
    """Continuous piecewise-linear fit with two breakpoints to 1 s medians of
    the headphones' yaw minus the reference's (up to any heading jump). The
    breakpoints are chosen by least squares over a grid of step_s, each
    segment at least min_seg_s long. Slopes in deg/min, breakpoints in s from
    the start, rms residual in deg (S6: the day-1 desk-work description)."""
    if name not in ser:
        return None
    t = ser["t"]
    e = h.wrap_deg(ser[name][:, 0] - ser["reference"][:, 0])
    jumps = r.get("heading_jumps") or []
    t_end = min(t[-1], jumps[0]["t_s"] - 1.0) if jumps else t[-1]
    ok = np.isfinite(e) & (t <= t_end)
    sec = np.arange(t[0], t_end - 1, 1.0)
    idx = np.searchsorted(t, sec)
    y = np.full(len(sec), np.nan)
    for k in range(len(sec)):
        seg = slice(idx[k], idx[k] + int(round(1.0 / h.ALIGN_DT)))
        v = e[seg][ok[seg]]
        if len(v) > 20:
            y[k] = np.median(v)
    x = sec - t[0]
    fin = np.isfinite(y)
    x, y = x[fin], y[fin]
    best = None
    grid = np.arange(min_seg_s, x[-1] - min_seg_s, step_s)
    for b1 in grid:
        for b2 in grid[grid >= b1 + min_seg_s]:
            X = np.stack([np.ones_like(x), x, np.maximum(x - b1, 0), np.maximum(x - b2, 0)], 1)
            with np.errstate(all="ignore"):  # spurious matmul warnings from numpy 2 on Apple's BLAS (see htlib.qaverage)
                beta, *_ = np.linalg.lstsq(X, y, rcond=None)
                rss = float(np.sum((y - X @ beta) ** 2))
            if best is None or rss < best[0]:
                best = (rss, b1, b2, beta)
    if best is None:
        return None
    rss, b1, b2, beta = best
    s1 = beta[1] * 60
    return {"breakpoints_s": [float(b1), float(b2)], "slopes_deg_per_min": [float(s1), float(s1 + beta[2] * 60),
                                                                           float(s1 + (beta[2] + beta[3]) * 60)],
            "rms_residual_deg": float(np.sqrt(rss / len(y))), "seconds": int(len(y))}
