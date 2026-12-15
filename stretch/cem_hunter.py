"""ST2 · Săn kịch bản thất bại hiếm bằng Cross-Entropy Method (CEM) với ngân sách đúng 120 lượt `run_episode`.

Không gian tìm kiếm: (v_init, gap_cut, extra_delay_s). Thất bại = va chạm HOẶC min_ttc < 0,4 s.
Chạy:  .\\.venv\\Scripts\\python stretch\\cem_hunter.py [--planner PercMLP_plus] [--repeat 20]
"""
from __future__ import annotations

import argparse

import numpy as np

from _common import sim
from starter.scenarios import min_ttc

BUDGET, ITERS, POP, ELITE_FRAC, SMOOTH, STD_FLOOR_FRAC = 120, 6, 20, 0.25, 0.7, 0.05
TTC_FAIL = 0.4
GAP_RANGE, V_RANGE = (0.6, 3.6), (1.4, 2.0)
DELAY_BANDS = {"0-0,2 s": (0.0, 0.2), "0,4-0,8 s": (0.4, 0.8)}


class BudgetedSim:
    """Bọc `sim.run_episode`, đếm số lần gọi và chặn khi vượt ngân sách."""

    def __init__(self, planner: str, budget: int = BUDGET):
        self.planner, self.budget, self.call_count = planner, budget, 0

    def danger(self, x: np.ndarray) -> tuple[float, bool]:
        if self.call_count >= self.budget:
            raise RuntimeError("vượt ngân sách lượt gọi run_episode")
        self.call_count += 1
        v_init, gap_cut, delay = (float(x[0]), float(x[1]), float(x[2]))
        ep = sim.run_episode(self.planner, {"v_init": v_init, "t_cut": 2.0, "gap_cut": gap_cut, "v_lead": 0.05},
                             extra_delay_s=delay)
        ttc = min_ttc(ep["gaps_m"], ep["ego_speeds"], ep["lead_speeds"])
        failed = bool(ep["collided"]) or ttc < TTC_FAIL
        # Điểm nguy hiểm (càng thấp càng nguy hiểm): va chạm = -1, ngược lại min_ttc (có chặn trên để ổn định).
        return (-1.0 if ep["collided"] else min(ttc, 10.0)), failed


def box(delay_band):
    lo = np.array([V_RANGE[0], GAP_RANGE[0], delay_band[0]])
    hi = np.array([V_RANGE[1], GAP_RANGE[1], delay_band[1]])
    return lo, hi


def run_cem(planner: str, delay_band, seed: int) -> dict:
    lo, hi = box(delay_band)
    rng = np.random.default_rng(seed)
    env = BudgetedSim(planner)
    mu, sd = (lo + hi) / 2.0, (hi - lo) / 3.0
    floor = STD_FLOOR_FRAC * (hi - lo)
    n_elite = max(1, int(round(ELITE_FRAC * POP)))
    failures, first_fail_call = 0, None
    for _ in range(ITERS):
        xs = np.clip(rng.normal(mu, sd, size=(POP, 3)), lo, hi)
        scores = []
        for x in xs:
            s, failed = env.danger(x)
            scores.append(s)
            if failed:
                failures += 1
                first_fail_call = first_fail_call or env.call_count
        elite = xs[np.argsort(scores, kind="stable")[:n_elite]]
        mu = SMOOTH * elite.mean(axis=0) + (1 - SMOOTH) * mu
        sd = np.maximum(SMOOTH * elite.std(axis=0) + (1 - SMOOTH) * sd, floor)
    return {"failures": failures, "calls": env.call_count, "first_fail": first_fail_call, "mu": mu}


def run_mc(planner: str, delay_band, seed: int) -> dict:
    lo, hi = box(delay_band)
    rng = np.random.default_rng(seed)
    env = BudgetedSim(planner)
    failures, first_fail_call = 0, None
    for x in rng.uniform(lo, hi, size=(BUDGET, 3)):
        _, failed = env.danger(x)
        if failed:
            failures += 1
            first_fail_call = first_fail_call or env.call_count
    return {"failures": failures, "calls": env.call_count, "first_fail": first_fail_call}


def delay_sensitivity(planner: str) -> None:
    """Bảng min_ttc theo (khoảng hở × trễ) tại v_init=1,85 (C = va chạm) và tỷ lệ thất bại ở khoảng hở >= 1,4 m.

    Gọi `run_episode` trực tiếp, KHÔNG tính vào ngân sách 120 lượt của CEM/MC (chỉ là phép chẩn đoán).
    """
    delays = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8]

    def one(g, v, d):
        ep = sim.run_episode(planner, {"v_init": v, "t_cut": 2.0, "gap_cut": g, "v_lead": 0.05}, extra_delay_s=d)
        return bool(ep["collided"]), min_ttc(ep["gaps_m"], ep["ego_speeds"], ep["lead_speeds"])

    print(f"\n== Độ nhạy theo trễ của {planner} (min_ttc giây; C = va chạm), v_init=1,85")
    print("gap \\ delay " + "".join(f"{d:>7}" for d in delays))
    for g in (0.8, 1.0, 1.2, 1.4, 1.8, 2.4, 3.0):
        print(f"{g:<12}" + "".join(f"{('C' if c else f'{tt:.2f}'):>7}" for c, tt in (one(g, 1.85, d) for d in delays)))
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(400):
        v, g, d = rng.uniform(*V_RANGE), rng.uniform(1.4, GAP_RANGE[1]), rng.uniform(0.0, 0.8)
        c, tt = one(g, v, d)
        rows.append((d, c or tt < TTC_FAIL))
    r = np.array(rows, dtype=float)
    lo, hi = r[:, 0] < 0.4, r[:, 0] >= 0.4
    print(f"Khoảng hở >= 1,4 m, trễ ~ U[0; 0,8], 400 mẫu: thất bại khi trễ < 0,4 s = {int(r[lo,1].sum())}/{int(lo.sum())}; "
          f"khi trễ >= 0,4 s = {int(r[hi,1].sum())}/{int(hi.sum())}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", default="PercMLP_plus")
    ap.add_argument("--repeat", type=int, default=20, help="số seed độc lập để so CEM với Monte Carlo")
    a = ap.parse_args()
    print(f"planner={a.planner}, ngân sách={BUDGET} lượt (={ITERS} vòng × {POP} mẫu, elite {ELITE_FRAC:.0%}), "
          f"thất bại = va chạm hoặc min_ttc<{TTC_FAIL}")
    print(f"không gian: v_init {V_RANGE}, gap_cut {GAP_RANGE}")
    for label, band in DELAY_BANDS.items():
        # Kiểm tra tất định + đúng ngân sách
        r1, r2 = run_cem(a.planner, band, seed=0), run_cem(a.planner, band, seed=0)
        deterministic = r1["failures"] == r2["failures"] and np.allclose(r1["mu"], r2["mu"])
        assert r1["calls"] == BUDGET, f"call_count={r1['calls']} != {BUDGET}"
        cem = [run_cem(a.planner, band, seed=s) for s in range(a.repeat)]
        mc = [run_mc(a.planner, band, seed=s) for s in range(a.repeat)]
        assert all(r["calls"] == BUDGET for r in cem + mc)
        cf, mf = np.array([r["failures"] for r in cem]), np.array([r["failures"] for r in mc])
        print(f"\n-- extra_delay_s ∈ [{band[0]}, {band[1]}] ({label})")
        print(f"   call_count == {r1['calls']} (CEM, seed 0) ; tất định với cùng seed: {deterministic}")
        print(f"   thất bại / {BUDGET} lượt, TB qua {a.repeat} seed:  CEM {cf.mean():.1f} (min {cf.min()}, max {cf.max()})"
              f"  |  Monte Carlo đều {mf.mean():.1f} (min {mf.min()}, max {mf.max()})")
        print(f"   CEM > MC ở {int((cf > mf).sum())}/{a.repeat} seed, hoà {int((cf == mf).sum())}, thua {int((cf < mf).sum())}")
        ff = [r["first_fail"] for r in cem if r["first_fail"]]
        fm = [r["first_fail"] for r in mc if r["first_fail"]]
        print(f"   lượt gọi đến thất bại đầu tiên (TB): CEM {np.mean(ff) if ff else float('nan'):.1f} ({len(ff)}/{a.repeat} seed có) "
              f"| MC {np.mean(fm) if fm else float('nan'):.1f} ({len(fm)}/{a.repeat} seed có)")
        print(f"   tâm CEM cuối (seed 0): v_init={r1['mu'][0]:.2f}, gap_cut={r1['mu'][1]:.2f}, extra_delay_s={r1['mu'][2]:.3f}")
    delay_sensitivity(a.planner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
