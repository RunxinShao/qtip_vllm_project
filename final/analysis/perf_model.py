"""A two-part performance model for QTIP in vLLM, built only from measurements in the repo.

Part 1 - composition check (no fitted parameters).
    End-to-end time per output token (TPOT) at concurrency c is predicted as
        TPOT_qtip(c) = TPOT_bf16(c) + 32 * (t_qtip_layer(c) - t_bf16_layer(c))
    where t_*_layer(c) are the measured linear-layer kernel times of one decoder layer with c
    tokens per step (stage2/bench_kernels.py). If this matches the measured QTIP TPOT, the whole
    end-to-end gap between QTIP and BF16 is explained by the linear layers, and nothing else in
    vLLM (scheduling, attention, memory) behaves differently for QTIP.

Part 2 - batch-1 cross-GPU model (two calibrated constants per architecture).
    BF16 linear layers are bandwidth-bound:      t = bytes / (eta * B)
    QTIP fused decode is decode-throughput-bound: t = (weights / 2) / (kappa * SMs * f_clock)
    (each trellis state yields 2 weights). eta and kappa are calibrated on the two GPUs measured
    (A100, L40S); other GPUs get a prediction band spanning both calibrations. This is a model,
    not a measurement, and every output is labelled as such.

Part 3 - headroom: an optimistic bound on what a kernel that decodes each weight once per step,
    shared by all tokens, could reach at 4-128 concurrent requests (see headroom()).

Part 4 - out-of-sample test: the RTX 4090 was measured after the model was frozen (its constants
    still come from A100 and L40S only); out_of_sample() compares its predictions with the
    measured kernels and serving sweep, and repeats the Part 1 composition check on it.
    out_of_sample_tpot() does the same for the H200 (serving sweep only, no kernel benchmark);
    its prediction was committed before the H200 was measured.

Usage:  python final/analysis/perf_model.py      (writes final/analysis/out/*.json)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"

# Public specifications: memory bandwidth (TB/s), SM count, boost clock (GHz), architecture.
# "measured" marks the GPUs the repository has data for.
GPUS = {
    "A100 SXM4 80GB": dict(bw=2.039, sms=108, ghz=1.410, arch="Ampere", measured="a100"),
    "A100 PCIe 80GB": dict(bw=1.935, sms=108, ghz=1.410, arch="Ampere", measured="a100-kernel"),
    "L40S": dict(bw=0.864, sms=142, ghz=2.520, arch="Ada", measured="l40s"),
    "H100 SXM5": dict(bw=3.35, sms=132, ghz=1.980, arch="Hopper"),
    "H200": dict(bw=4.8, sms=132, ghz=1.980, arch="Hopper"),
    "RTX 4090": dict(bw=1.008, sms=128, ghz=2.520, arch="Ada"),
    "RTX 3090": dict(bw=0.936, sms=82, ghz=1.695, arch="Ampere"),
    "A10": dict(bw=0.600, sms=72, ghz=1.695, arch="Ampere"),
    "L4": dict(bw=0.300, sms=58, ghz=2.040, arch="Ada"),
}
BF16_BYTES_PER_LAYER = 2 * data.WEIGHTS_PER_LAYER
AWQ_BYTES_PER_LAYER = data.WEIGHTS_PER_LAYER * 4.16 / 8   # 4-bit + group-128 scales/zeros
STATES_PER_LAYER = data.WEIGHTS_PER_LAYER / 2


def composition(gpus=("a100", "l40s")):
    rows = []
    for gpu in gpus:
        sweep = data.sweep(gpu)
        kern, _ = data.kernels(gpu)
        for bits in (2, 3, 4):
            for c in (1, 4, 16, 64, 128):
                cfg = f"qtip{bits}"
                if ("bf16", c) not in sweep or (cfg, c) not in sweep or (bits, c) not in kern:
                    continue
                k = kern[(bits, c)]
                gap_ms = data.N_LAYERS * (k["qtip"] - k["bf16"]) / 1000
                pred = sweep[("bf16", c)]["tpot"] + gap_ms
                meas = sweep[(cfg, c)]["tpot"]
                rows.append({"gpu": gpu, "config": cfg, "concurrency": c,
                             "bf16_tpot": sweep[("bf16", c)]["tpot"], "linear_gap_ms": gap_ms,
                             "predicted_tpot": pred, "measured_tpot": meas,
                             "error_pct": 100 * (pred - meas) / meas})
    return rows


def calibrate():
    """eta (achieved fraction of peak bandwidth, BF16 GEMV) and kappa (QTIP 2-bit trellis states
    decoded per SM per clock, fused path, torch.compile'd apply incl. Hadamard) per GPU, plus the
    non-linear-layer overhead of one decode step derived from BF16 TPOT at concurrency 1."""
    cal = {}
    for gpu, spec_name in (("a100", "A100 PCIe 80GB"), ("l40s", "L40S")):
        spec = GPUS[spec_name]
        kern, name = data.kernels(gpu)
        t_bf16 = kern[(2, 1)]["bf16"] * 1e-6
        t_q2 = kern[(2, 1)]["qtip"] * 1e-6
        eta = BF16_BYTES_PER_LAYER / t_bf16 / (spec["bw"] * 1e12)
        kappa = STATES_PER_LAYER / t_q2 / (spec["sms"] * spec["ghz"] * 1e9)
        cal[gpu] = {"device": name, "eta": eta, "kappa": kappa,
                    "bf16_layer_us": t_bf16 * 1e6, "qtip2_layer_us": t_q2 * 1e6}
    # Fixed per-step overhead: TPOT_bf16(c=1) - 32 linear layers - LM head read (bandwidth-bound).
    for gpu, spec_name in (("a100", "A100 SXM4 80GB"), ("l40s", "L40S")):
        spec = GPUS[spec_name]
        tpot = data.sweep(gpu)[("bf16", 1)]["tpot"] * 1e-3
        eta = cal[gpu]["eta"]
        lin = data.N_LAYERS * BF16_BYTES_PER_LAYER / (eta * spec["bw"] * 1e12)
        lm = data.LM_HEAD_BYTES / (eta * spec["bw"] * 1e12)
        cal[gpu]["fixed_ms"] = (tpot - lin - lm) * 1e3
        # AWQ (Marlin) achieved bandwidth, from its measured TPOT at concurrency 1.
        awq = data.sweep(gpu)[("awq4", 1)]["tpot"] * 1e-3
        t_awq_layer = (awq - lm - cal[gpu]["fixed_ms"] * 1e-3) / data.N_LAYERS
        cal[gpu]["eta_awq"] = AWQ_BYTES_PER_LAYER / t_awq_layer / (spec["bw"] * 1e12)
    return cal


def cross_check(cal):
    """Out-of-sample test of the SM x clock scaling: calibrate kappa on A100 only and predict
    the L40S QTIP 2-bit layer time and TPOT."""
    s = GPUS["L40S"]
    k = cal["a100"]["kappa"]
    layer = STATES_PER_LAYER / (k * s["sms"] * s["ghz"] * 1e9)
    lm = data.LM_HEAD_BYTES / (cal["l40s"]["eta"] * s["bw"] * 1e12)
    tpot = data.N_LAYERS * layer + lm + cal["l40s"]["fixed_ms"] * 1e-3
    meas_layer = cal["l40s"]["qtip2_layer_us"]
    meas_tpot = data.sweep("l40s")[("qtip2", 1)]["tpot"]
    return {"predicted_layer_us": layer * 1e6, "measured_layer_us": meas_layer,
            "layer_error_pct": 100 * (layer * 1e6 - meas_layer) / meas_layer,
            "predicted_tpot_ms": tpot * 1e3, "measured_tpot_ms": meas_tpot,
            "tpot_error_pct": 100 * (tpot * 1e3 - meas_tpot) / meas_tpot}


def boundaries(cal):
    """QTIP 2-bit and the other format have equal linear-layer time at batch 1 when
    SMs x GHz = slope x bandwidth (TB/s). Returns the slope band for BF16 and AWQ."""
    out = {}
    for other, bytes_per_layer, eta_key in (("bf16", BF16_BYTES_PER_LAYER, "eta"),
                                            ("awq4", AWQ_BYTES_PER_LAYER, "eta_awq")):
        slopes = [STATES_PER_LAYER * c[eta_key] * 1e12 / (c["kappa"] * bytes_per_layer * 1e9)
                  for c in cal.values()]
        out[other] = sorted(slopes)
    return out


def predict(cal):
    etas = sorted(c["eta"] for c in cal.values())
    kappas = sorted(c["kappa"] for c in cal.values())
    fixed = sorted(c["fixed_ms"] for c in cal.values())
    out = {}
    for name, s in GPUS.items():
        bw = s["bw"] * 1e12
        # Per-architecture kappa when it was measured; otherwise the band over both.
        if s["arch"] == "Ampere":
            ks = [cal["a100"]["kappa"]] * 2
        elif s["arch"] == "Ada":
            ks = [cal["l40s"]["kappa"]] * 2
        else:
            ks = kappas
        bf16_layer = [BF16_BYTES_PER_LAYER / (e * bw) for e in (etas[1], etas[0])]
        q2_bytes = BF16_BYTES_PER_LAYER / 8          # 2 bits per weight
        q2_layer = [max(STATES_PER_LAYER / (k * s["sms"] * s["ghz"] * 1e9), q2_bytes / (etas[1] * bw))
                    for k in (ks[1], ks[0])]
        lm = [data.LM_HEAD_BYTES / (e * bw) for e in (etas[1], etas[0])]
        bf16_tpot = [data.N_LAYERS * bf16_layer[i] + lm[i] + fixed[i] * 1e-3 for i in (0, 1)]
        q2_tpot = [data.N_LAYERS * q2_layer[i] + lm[i] + fixed[i] * 1e-3 for i in (0, 1)]
        # Speed-up band: best case pairs fast QTIP with slow BF16 and vice versa.
        speedup = sorted([bf16_tpot[0] / q2_tpot[1], bf16_tpot[1] / q2_tpot[0]])
        if s["arch"] == "Ampere":
            ea = [cal["a100"]["eta_awq"]] * 2
        elif s["arch"] == "Ada":
            ea = [cal["l40s"]["eta_awq"]] * 2
        else:
            ea = sorted(c["eta_awq"] for c in cal.values())
        awq_tpot = [data.N_LAYERS * AWQ_BYTES_PER_LAYER / (e * bw) + lm[i] + fixed[i] * 1e-3
                    for i, e in enumerate((ea[1], ea[0]))]
        vs_awq = sorted([awq_tpot[0] / q2_tpot[1], awq_tpot[1] / q2_tpot[0]])
        out[name] = {**s,
                     "awq4_tpot_ms": [x * 1e3 for x in awq_tpot],
                     "qtip2_speedup_vs_awq4": vs_awq,
                     "bf16_layer_us": [x * 1e6 for x in bf16_layer],
                     "qtip2_layer_us": [x * 1e6 for x in q2_layer],
                     "bf16_tpot_ms": [x * 1e3 for x in bf16_tpot],
                     "qtip2_tpot_ms": [x * 1e3 for x in q2_tpot],
                     "qtip2_speedup_vs_bf16": speedup,
                     "compute_per_bandwidth": s["sms"] * s["ghz"] / s["bw"]}
    return out


def out_of_sample(cal, pred, gpu="rtx4090", spec_name="RTX 4090"):
    """Compare the frozen model's predictions for a GPU it was not built from with measurements.
    Returns None until that GPU's kernel results exist."""
    if not (data.S2 / f"kernels_{gpu}.json").exists():
        return None
    kern, device = data.kernels(gpu)
    s, p = GPUS[spec_name], pred[spec_name]
    k1 = kern[(2, 1)]

    def band(predicted, measured):
        lo, hi = min(predicted), max(predicted)
        mid = (lo + hi) / 2
        return {"predicted": [lo, hi], "measured": measured, "inside": lo <= measured <= hi,
                "error_vs_mid_pct": 100 * (mid - measured) / measured}

    res = {"gpu": gpu, "device": device, "spec": spec_name,
           "bf16_layer_us": band(p["bf16_layer_us"], k1["bf16"]),
           "qtip2_layer_us": band(p["qtip2_layer_us"], k1["qtip"]),
           "eta": BF16_BYTES_PER_LAYER / (k1["bf16"] * 1e-6) / (s["bw"] * 1e12),
           "kappa": STATES_PER_LAYER / (k1["qtip"] * 1e-6) / (s["sms"] * s["ghz"] * 1e9),
           "kappa_same_arch": cal["l40s" if s["arch"] == "Ada" else "a100"]["kappa"]}
    sweep = data.sweep(gpu)
    if all((c, 1) in sweep for c in ("bf16", "qtip2")):
        t = {c: sweep[(c, 1)]["tpot"] for c in data.CONFIGS if (c, 1) in sweep}
        res["tpot_ms"] = {"bf16": band(p["bf16_tpot_ms"], t["bf16"]),
                          "qtip2": band(p["qtip2_tpot_ms"], t["qtip2"])}
        res["measured_tpot_ms_c1"] = t
        res["qtip2_speedup_vs_bf16"] = band(p["qtip2_speedup_vs_bf16"], t["bf16"] / t["qtip2"])
        if "awq4" in t:
            res["tpot_ms"]["awq4"] = band(p["awq4_tpot_ms"], t["awq4"])
            res["qtip2_speedup_vs_awq4"] = band(p["qtip2_speedup_vs_awq4"], t["awq4"] / t["qtip2"])
        comp = composition((gpu,))
        if comp:
            errs = [abs(r["error_pct"]) for r in comp]
            res["composition"] = comp
            res["composition_error"] = {
                "max_abs_pct_all": max(errs), "mean_abs_pct_all": sum(errs) / len(errs),
                "max_abs_pct_2_3bit": max([abs(r["error_pct"]) for r in comp
                                           if r["config"] != "qtip4"], default=None)}
    return res


def out_of_sample_tpot(pred, gpu="h200", spec_name="H200"):
    """Same comparison as out_of_sample() for a GPU with serving measurements but no kernel
    benchmark: the frozen batch-1 predictions vs. the measured TPOT at concurrency 1.
    The H200 prediction was committed (de69388, 2026-12-14) before the H200 sweep ran
    (job 12509561, 2026-12-15); the model was not changed afterwards."""
    if not (data.S2 / gpu / "sweep").exists():
        return None
    sweep = data.sweep(gpu)
    if not all((c, 1) in sweep for c in ("bf16", "awq4", "qtip2")):
        return None
    p = pred[spec_name]
    t = {c: sweep[(c, 1)]["tpot"] for c in data.CONFIGS if (c, 1) in sweep}

    def band(predicted, measured):
        lo, hi = min(predicted), max(predicted)
        mid = (lo + hi) / 2
        return {"predicted": [lo, hi], "measured": measured, "inside": lo <= measured <= hi,
                "error_vs_mid_pct": 100 * (mid - measured) / measured}

    return {"gpu": gpu, "spec": spec_name, "measured_tpot_ms_c1": t,
            "tpot_ms": {"bf16": band(p["bf16_tpot_ms"], t["bf16"]),
                        "qtip2": band(p["qtip2_tpot_ms"], t["qtip2"]),
                        "awq4": band(p["awq4_tpot_ms"], t["awq4"])},
            "qtip2_speedup_vs_bf16": band(p["qtip2_speedup_vs_bf16"], t["bf16"] / t["qtip2"]),
            "qtip2_speedup_vs_awq4": band(p["qtip2_speedup_vs_awq4"], t["awq4"] / t["qtip2"])}


def headroom():
    """Optimistic bound for a kernel that decodes each weight once per step and shares it across all
    tokens (the missing medium-batch kernel): linear time = QTIP's 1-token fused time (one decode
    pass) + the extra matmul work BF16 needs for c tokens. Plugged into the composition formula."""
    rows = []
    sweep = data.sweep("a100")
    kern, _ = data.kernels("a100")
    for bits in (2, 3, 4):
        for c in (1, 4, 16, 64, 128):
            k1, kc = kern[(bits, 1)], kern[(bits, c)]
            ideal = k1["qtip"] + (kc["bf16"] - k1["bf16"])
            bf16 = sweep[("bf16", c)]["tpot"]
            pred = bf16 + data.N_LAYERS * (ideal - kc["bf16"]) / 1000
            meas = sweep[(f"qtip{bits}", c)]["tpot"]
            rows.append({"config": f"qtip{bits}", "concurrency": c, "measured_tpot": meas,
                         "ideal_tpot": pred, "bf16_tpot": bf16, "potential_gain": meas / pred,
                         "ideal_speedup_vs_bf16": bf16 / pred})
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    comp = composition()
    cal = calibrate()
    pred = predict(cal)
    errs = [abs(r["error_pct"]) for r in comp]
    errs24 = [abs(r["error_pct"]) for r in comp if r["config"] != "qtip4"]
    summary = {"composition": comp, "calibration": cal, "predictions": pred,
               "cross_check_a100_to_l40s": cross_check(cal), "boundaries": boundaries(cal),
               "headroom_a100": headroom(), "out_of_sample_rtx4090": out_of_sample(cal, pred),
               "out_of_sample_h200": out_of_sample_tpot(pred),
               "composition_error": {"max_abs_pct_all": max(errs),
                                     "max_abs_pct_2_3bit": max(errs24),
                                     "mean_abs_pct_all": sum(errs) / len(errs)}}
    (OUT / "perf_model.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["composition_error"], indent=1))
    for gpu, c in cal.items():
        print(gpu, {k: round(v, 3) if isinstance(v, float) else v for k, v in c.items()})
    for name, p in pred.items():
        lo, hi = p["qtip2_speedup_vs_bf16"]
        print(f"{name:16s} BF16 TPOT {p['bf16_tpot_ms'][0]:5.1f}-{p['bf16_tpot_ms'][1]:5.1f} ms  "
              f"QTIP2 {p['qtip2_tpot_ms'][0]:5.1f}-{p['qtip2_tpot_ms'][1]:5.1f} ms  "
              f"speed-up {lo:.2f}-{hi:.2f}x  vs AWQ {p['qtip2_speedup_vs_awq4'][0]:.2f}-"
              f"{p['qtip2_speedup_vs_awq4'][1]:.2f}x")
    print("cross-check", json.dumps(summary["cross_check_a100_to_l40s"]))
    print("boundaries", json.dumps(summary["boundaries"]))
    oos = summary["out_of_sample_rtx4090"]
    if oos:
        print("out-of-sample", oos["device"], {k: v for k, v in oos.items()
                                               if k not in ("composition", "gpu", "device")})
    h200 = summary["out_of_sample_h200"]
    if h200:
        print("out-of-sample H200 (TPOT only)", {k: v for k, v in h200.items() if k != "gpu"})
    for r in summary["headroom_a100"]:
        print(f"headroom {r['config']} c={r['concurrency']:3d}: measured {r['measured_tpot']:5.1f} ms, "
              f"shared-decode bound {r['ideal_tpot']:5.1f} ms ({r['potential_gain']:.2f}x gain, "
              f"{r['ideal_speedup_vs_bf16']:.2f}x vs BF16)")


if __name__ == "__main__":
    main()
