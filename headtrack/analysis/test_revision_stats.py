"""Tests for revision_stats.py and the revision-1 additions to htlib.py
(per-step lags, motion-to-data with the impulsive lag, step ids, alignment on
chosen steps). Synthetic data with known truth; the session test reuses the
synthetic session of test_htlib.py.

    headtrack/analysis/.venv/bin/python headtrack/analysis/test_revision_stats.py
"""

import math
import shutil
import sys
import traceback

import numpy as np

import htlib as h
import revision_stats as rs
import test_htlib as T


def test_blocks_of():
    b = rs.blocks_of([0, 0, 1, 1, 0, 2, 0, 0, 3])
    assert list(b) == [0, 0, 1, 1, 1, 2, 2, 2, 3], b


def test_pooled_mae_ci():
    rng = np.random.default_rng(1)
    # two sessions, 40 blocks each; each block has its own mean error (between-block spread)
    parts = []
    for s in range(2):
        blk = np.repeat(np.arange(40), 100)
        a = np.abs(rng.normal(2.0, 0.5, 40))[blk] + rng.uniform(0, 0.01, len(blk))
        parts.append((a, blk))
    d = rs.pooled_mae_ci(parts)
    est = np.mean(np.concatenate([p[0] for p in parts]))
    assert abs(d["mae"] - est) < 1e-12
    assert d["ci_low"] < d["mae"] < d["ci_high"], d
    # the CI reflects 80 blocks, not 8000 samples: its half-width is near 1.96 * 0.5 / sqrt(80)
    half = (d["ci_high"] - d["ci_low"]) / 2
    assert 0.06 < half < 0.16, half
    assert d["n_blocks"] == 80 and d["n_samples"] == 8000 and d["n_sessions"] == 2
    # NaNs are ignored; a constant error gives a zero-width interval
    c = rs.pooled_mae_ci([(np.array([1.0, 1.0, np.nan, 1.0]), np.array([0, 1, 1, 2]))])
    assert c["mae"] == 1.0 and c["ci_low"] == 1.0 and c["ci_high"] == 1.0
    print("    pooled MAE %.3f [%.3f, %.3f] from 80 blocks" % (d["mae"], d["ci_low"], d["ci_high"]))


def _hold_series(gain, n_holds=24, seed=3):
    """Grid series with n_holds held poses (1.5 s each) and quick moves between:
    reference angles r, tracker angles gain * r."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, n_holds * 2.0, h.ALIGN_DT)
    ref = np.full((len(t), 3), np.nan)
    still = np.zeros(len(t), bool)
    for k in range(n_holds):
        m = (t >= 2.0 * k) & (t < 2.0 * k + 1.5)
        ref[m] = [rng.uniform(-50, 50), rng.uniform(-25, 25), rng.uniform(-10, 10)]
        still[m] = True
    ref[~still] = 0.0
    trk = gain * ref + rng.normal(0, 0.05, ref.shape)
    return {"t": t, "reference": ref, "still": still, "airpods": trk, "mediapipe": trk.copy(), "vision": trk.copy(),
            "step": np.zeros(len(t), int)}


def test_pair_scale():
    ser = _hold_series(1.10)
    out = rs.pair_scale([({"label": "X"}, {}, ser)], names=("airpods",), n_boot=400)
    g = out["airpods"]["all"]
    print("    pair-scale gain %.3f [%.3f, %.3f] from %d pairs (truth 1.10)" % (g["gain"], g["ci_low"], g["ci_high"], g["pairs"]))
    assert out["holds"]["X"] == 24
    # Euler-angle scaling is not exactly a rotation-angle scaling, so allow 2 %
    assert abs(g["gain"] - 1.10) < 0.022, g
    assert g["ci_low"] <= g["gain"] <= g["ci_high"]
    one = rs.pair_scale([({"label": "X"}, {}, _hold_series(1.0))], names=("airpods",), n_boot=200)["airpods"]["all"]
    assert abs(one["gain"] - 1.0) < 0.005, one


def test_drift_ci():
    rng = np.random.default_rng(5)
    t = np.arange(0, 600, h.ALIGN_DT)
    still = (t % 10) < 6  # 6 s still every 10 s
    ref = np.zeros((len(t), 3))
    ap = np.zeros((len(t), 3))
    ap[:, 0] = 1.5 * t / 60.0 + rng.normal(0, 0.2, len(t))
    ser = {"t": t, "reference": ref, "still": still, "airpods": ap}
    d = rs.drift_ci({"heading_jumps": []}, ser)
    print("    drift %.3f deg/min [%.3f, %.3f] from %d still periods (truth 1.5)" % (d["deg_per_min"], d["ci_low"], d["ci_high"], d["periods"]))
    assert abs(d["deg_per_min"] - 1.5) < 0.02 and d["ci_low"] < 1.5 < d["ci_high"] and d["periods"] == 60
    # a heading jump at 300 s: only the still periods before it count
    d2 = rs.drift_ci({"heading_jumps": [{"t_s": 300.0}]}, ser)
    assert d2["periods"] == 30, d2


def test_session_step_lags_and_m2d():
    S = T.session()
    tr = S["res"]["trackers"]
    for name, truth in (("airpods", T.AIRPODS_LAG), ("mediapipe", T.WEBCAM_LAG), ("vision", T.WEBCAM_LAG)):
        L = tr[name]["latency_ms"]
        steps = L["impulsive_steps"]
        got = [x["lag_ms"] for x in steps if x["lag_ms"] is not None]
        assert len(steps) == len(S["truth"]["traj"].windows["impulsive"])
        assert len(got) >= 0.5 * len(steps), (name, len(got), len(steps))
        med = float(np.median(got))
        print("    %s per-step lag median %.2f ms over %d/%d steps (truth %.1f)" % (name, med, len(got), len(steps), truth * 1e3))
        assert abs(med - truth * 1e3) < 2.0, (name, med)
        mi = L["motion_to_data_impulsive"]
        seg = L["by_segment"]["impulsive"]["sample_time_lag"]
        # same internal delays as motion_to_data, shifted by (impulsive lag - whole-session lag)
        shift = seg - L["sample_time_lag"]
        assert abs(mi["median"] - (L["motion_to_data"]["median"] + shift)) < 1e-6
    assert "step" in S["series"] and S["series"]["step"].max() >= 2
    assert S["res"]["alignment_fitted_on"] == "whole session"


def test_session_align_steps():
    """Alignment fitted on a few protocol steps only still recovers A and B."""
    S = T.session()
    n_steps = int(S["series"]["step"].max())
    res, ser = h.analyze_session(S["dir"], keep_series=True, align_steps=(1, n_steps // 3))
    assert res["alignment_fitted_on"] == "protocol steps 1-%d" % (n_steps // 3)
    am = res["trackers"]["mediapipe"]["alignment"]
    eA, eB = T.angle_deg(am["A"], T.A_MP), T.angle_deg(am["B"], T.B_MP)
    print("    mediapipe, alignment on steps 1-%d: A error %.3f deg, B error %.3f deg" % (n_steps // 3, eA, eB))
    assert eA < 1.0 and eB < 1.0
    full = S["res"]["trackers"]["mediapipe"]["agreement_latency_compensated_deg"]["moving"]["yaw"]["mae"]
    part = res["trackers"]["mediapipe"]["agreement_latency_compensated_deg"]["moving"]["yaw"]["mae"]
    assert part < full + 0.5, (part, full)


def test_session_agreement_coverage_camera():
    S = T.session()
    core = [({"label": "syn"}, S["res"], S["series"])]
    own = rs.agreement(core, "mediapipe", "own")
    com = rs.agreement(core, "mediapipe", "common")
    nd = rs.agreement(core, "airpods", "own", detrend=False)
    dt = rs.agreement(core, "airpods", "own", detrend=True)
    for st in ("still", "moving"):
        for ax in ("yaw", "pitch", "roll"):
            assert own[st][ax]["pooled"]["n_samples"] >= com[st][ax]["pooled"]["n_samples"]
    # 1.5 deg/min of drift over 4 min: undetrended yaw error is larger than detrended
    assert nd["still"]["yaw"]["pooled"]["mae"] > dt["still"]["yaw"]["pooled"]["mae"] + 0.5
    cov = rs.coverage(core, "mediapipe")
    assert cov["all"]["common_share"] <= cov["all"]["share"] <= 1.0
    print("    mediapipe pose share %.2f, common %.2f; airpods still yaw MAE %.2f (not detrended) vs %.2f"
          % (cov["all"]["share"], cov["all"]["common_share"], nd["still"]["yaw"]["pooled"]["mae"], dt["still"]["yaw"]["pooled"]["mae"]))
    cd = rs.camera_delay(S["dir"])
    s = h.Session(S["dir"])
    truth = float(np.median((s.camera["delivered_ns"] - s.camera["pts_ns"]) / 1e6))
    assert abs(cd["median_ms"] - truth) < 1e-9 and cd["per_minute_median_ms"], cd
    assert cd["p5_ms"] <= cd["median_ms"] <= cd["p95_ms"]


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print("  ok   %s" % t.__name__)
        except Exception:
            failed += 1
            print("  FAIL %s" % t.__name__)
            traceback.print_exc()
    for d in T.TEMP_DIRS:
        shutil.rmtree(d, ignore_errors=True)
    print("%d tests, %d failed" % (len(TESTS), failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
