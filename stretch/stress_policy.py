"""Bộ thử tải cho `safe_policy_action` (thử thách mở): sinh kịch bản khắc nghiệt ngẫu nhiên và chấm
theo đúng công thức của evaluate.py (va chạm = 0; ngược lại progress * 0.8**near_miss * 0.9**hard_brake).

Chạy:  .\\.venv\\Scripts\\python stretch\\stress_policy.py [--n 400] [--seed 1]
Không đọc dữ liệu MSHV nên không gắn cứng tham số theo dữ liệu riêng.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import sim  # noqa: E402
from starter import release_gate as rg  # noqa: E402


def make_scenarios(n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        wet = bool(rng.random() < 0.4)
        sc = {
            "v_init": float(rng.uniform(1.4, 2.0)),
            "t_cut": float(rng.uniform(1.0, 3.5)),
            "gap_cut": float(rng.uniform(1.2, 3.6)),
            "v_lead": float(rng.uniform(0.0, 0.6)),
            "gap_rear": float(rng.uniform(2.2, 3.2)),
            "road_wet": wet,
            "brake_eff": float(rng.uniform(0.55, 0.85)) if wet else 1.0,
            "base_delay_s": float(rng.choice([0.05, 0.10, 0.20, 0.30, 0.40])),
            "sensor_noise_std": float(rng.choice([0.0, 0.05, 0.15, 0.25])),
            "frame_drop_p": float(rng.choice([0.0, 0.1, 0.3, 0.5])),
            "x_goal": float(rng.choice([12.5, 12.5, 16.0, 20.0])),
            "cross_duration": float(rng.uniform(2.0, 3.0)),
            "seed": int(rng.integers(0, 1_000_000)),
        }
        if rng.random() < 0.3:
            sc["sudden_stop_t"] = float(sc["t_cut"] + rng.uniform(0.3, 1.5))
        out.append(sc)
    return out


# Ca biên có chủ đích (gap sát, vật cản đứng yên, trễ cao + ướt + rớt khung đồng thời).
EDGE = [
    {"v_init": 2.0, "t_cut": 2.0, "gap_cut": 1.2, "v_lead": 0.0, "gap_rear": 2.7},
    {"v_init": 2.0, "t_cut": 2.0, "gap_cut": 1.4, "v_lead": 0.0, "gap_rear": 2.7, "base_delay_s": 0.4,
     "road_wet": True, "brake_eff": 0.6, "frame_drop_p": 0.5, "sensor_noise_std": 0.25},
    {"v_init": 1.4, "t_cut": 1.0, "gap_cut": 3.6, "v_lead": 0.6, "gap_rear": 2.7},
    {"v_init": 1.85, "t_cut": 2.0, "gap_cut": 2.0, "v_lead": 0.3, "gap_rear": 2.7, "sudden_stop_t": 2.6},
    {"v_init": 1.65, "t_cut": 6.0, "gap_cut": 2.5, "v_lead": 0.2, "gap_rear": 2.7, "x_goal": 25.0},
]


def score(policy, scs: list[dict]) -> dict:
    sc_list, crash, ps, nm, hb, succ = [], 0, [], 0, 0, 0
    for sc in scs:
        ep = sim.run_custom_policy_episode(policy, sc)
        s = 0.0 if ep["collided"] else ep["progress"] * 0.8 ** ep["near_misses"] * 0.9 ** ep["hard_brakes"]
        crash += int(ep["collided"])
        nm += ep["near_misses"]
        hb += ep["hard_brakes"]
        succ += int(ep["success"])
        sc_list.append(s)
        ps.append(ep["progress"])
    n = len(scs)
    mean = float(np.mean(sc_list))
    frac = float(np.clip((mean - 0.45) / (0.98 - 0.45) - 0.5 * crash / n, 0.0, 1.0))
    return {"n": n, "crash": crash / n, "mean_score": mean, "frac_of_15": frac, "progress": float(np.mean(ps)),
            "near_miss/ep": nm / n, "hard_brake/ep": hb / n, "success": succ / n}


def fmt(name: str, r: dict) -> str:
    return (f"{name:<18} crash={r['crash']*100:5.1f}%  score={r['mean_score']:.3f}  progress={r['progress']:.3f}  "
            f"near/ep={r['near_miss/ep']:.2f}  hard/ep={r['hard_brake/ep']:.2f}  -> {r['frac_of_15']*15:5.2f}/15")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    scs = make_scenarios(a.n, a.seed)
    policies = {
        "safe_policy_action": rg.safe_policy_action,
        "base PercMLP": lambda o: o["base_perc_cmd"],
        "crawl 0.5 m/s": lambda o: float(np.clip(1.0 * (0.5 - o["v_ego"]), -2.4, 1.0)),
    }
    print(f"== {a.n} kịch bản ngẫu nhiên (seed={a.seed})")
    for name, pol in policies.items():
        print(fmt(name, score(pol, scs)))
    print("== ca biên")
    print(fmt("safe_policy_action", score(rg.safe_policy_action, EDGE)))
    for i, sc in enumerate(EDGE):
        ep = sim.run_custom_policy_episode(rg.safe_policy_action, sc)
        print(f"  edge{i}: collided={ep['collided']} progress={ep['progress']:.2f} near={ep['near_misses']} hard={ep['hard_brakes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
