"""Tìm tham số `_SAFE_POLICY_PARAMS` bằng random search trên bộ A, kiểm chứng trên bộ B (seed khác, không dùng để chọn)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_policy import make_scenarios, score  # noqa: E402
from starter import release_gate as rg  # noqa: E402

RANGES = {
    "k_cruise": (0.6, 1.5), "wet_eff": (0.45, 0.8), "margin": (0.2, 0.9), "margin_wet": (0.0, 0.6),
    "margin_age": (0.0, 1.5), "req_gain": (1.0, 1.6), "d0": (0.3, 1.0), "th": (0.2, 0.8),
    "k_gap": (0.3, 1.2), "k_close": (0.4, 1.4), "soft_floor": (-1.94, -1.5),
}


def evaluate(p, scs):
    return score(lambda o: rg._safe_policy_core(o, p), scs)


def main(n_trials=int(sys.argv[1]) if len(sys.argv) > 1 else 60):
    A = make_scenarios(250, seed=101)
    B = make_scenarios(400, seed=202)
    rng = np.random.default_rng(0)
    best_p, best = dict(rg._SAFE_POLICY_PARAMS), None
    best = evaluate(best_p, A)
    print("mặc định A:", round(best["frac_of_15"] * 15, 2), best["crash"], round(best["mean_score"], 3))
    for t in range(n_trials):
        # tìm cục bộ quanh nghiệm tốt nhất để tinh chỉnh dần
        p = {k: float(np.clip(best_p[k] + rng.normal(0, 0.12 * (RANGES[k][1] - RANGES[k][0])), *RANGES[k])) for k in RANGES}
        r = evaluate(p, A)
        if (r["frac_of_15"], -r["crash"]) > (best["frac_of_15"], -best["crash"]):
            best, best_p = r, p
            print(f"trial {t}: A={r['frac_of_15']*15:.2f}/15 crash={r['crash']*100:.1f}% hard={r['hard_brake/ep']:.2f}")
    rb = evaluate(best_p, B)
    rd = evaluate(rg._SAFE_POLICY_PARAMS, B)
    print("B mặc định:", round(rd["frac_of_15"] * 15, 2), "crash", rd["crash"], "hard", rd["hard_brake/ep"])
    print("B đã tune :", round(rb["frac_of_15"] * 15, 2), "crash", rb["crash"], "hard", rb["hard_brake/ep"])
    print({k: round(v, 3) for k, v in best_p.items()})


if __name__ == "__main__":
    main()
