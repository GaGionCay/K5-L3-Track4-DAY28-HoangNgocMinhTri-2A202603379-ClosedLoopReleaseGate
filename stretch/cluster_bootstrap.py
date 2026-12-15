"""ST1 · Bootstrap theo cụm cảnh so với bootstrap theo lượt (episode) và khoảng Wilson.

Chạy:  .\\.venv\\Scripts\\python stretch\\cluster_bootstrap.py [--sweep 20]
Tái dùng `starter.diagnosis.scene_cluster_bootstrap_ci` (CP4) và `wilson_interval`.
"""
from __future__ import annotations

import argparse
import shutil

import numpy as np

from _common import LAB, candidate_passes, generated_pack, scratch_dir
from lib.io import load_pack
from starter import diagnosis

N_BOOT, SEED = 2000, 13


def episode_bootstrap_ci(ep: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED, alpha: float = 0.05):
    """Bootstrap ngây thơ: lấy lại mẫu từng lượt có hoàn lại, bỏ qua cấu trúc cụm."""
    rng = np.random.default_rng(seed)
    x = np.asarray(ep, dtype=float)
    means = np.array([x[rng.integers(0, len(x), size=len(x))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def intervals(ep: np.ndarray, cluster_ids: np.ndarray) -> dict:
    k, n = int(np.sum(ep)), len(ep)
    w = diagnosis.wilson_interval(k, n)
    e = episode_bootstrap_ci(ep)
    c = diagnosis.scene_cluster_bootstrap_ci(ep.astype(float), cluster_ids, n_boot=N_BOOT, seed=SEED)
    return {"k": k, "n": n, "wilson": w, "episode": e, "cluster": c,
            "w_width": w[1] - w[0], "e_width": e[1] - e[0], "c_width": c[1] - c[0]}


def analyse(pack) -> dict:
    cids = np.asarray(pack.scenarios["cluster_id"])
    return {name: intervals(ep, cids) for name, ep in candidate_passes(pack).items()}, len(np.unique(cids))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", type=int, default=20, help="số bộ dữ liệu sinh thêm để so độ rộng (0 = bỏ qua)")
    a = ap.parse_args()

    res, n_clusters = analyse(load_pack(LAB / "data" / "my_data"))
    print(f"== Dữ liệu MSHV của bạn: 60 kịch bản, {n_clusters} cụm, n_boot={N_BOOT}, seed={SEED}")
    print(f"{'ứng viên':<16}{'k/n':>7}  {'Wilson':>17} {'rộng':>6}  {'Episode-BS':>17} {'rộng':>6}  {'Cluster-BS':>17} {'rộng':>6}")
    for name, r in res.items():
        f = lambda t: f"[{t[0]:.3f}, {t[1]:.3f}]"  # noqa: E731
        print(f"{name:<16}{r['k']:>3}/{r['n']:<3}  {f(r['wilson']):>17} {r['w_width']:6.3f}  {f(r['episode']):>17} "
              f"{r['e_width']:6.3f}  {f(r['cluster']):>17} {r['c_width']:6.3f}")

    if a.sweep > 0:
        tmp = scratch_dir("st1_")
        try:
            rows = []
            for seed in range(1, a.sweep + 1):
                r, _ = analyse(generated_pack(seed, tmp))
                for name, v in r.items():
                    rows.append((name, v["k"] / v["n"], v["w_width"], v["e_width"], v["c_width"]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        arr = np.array([[r[1], r[2], r[3], r[4]] for r in rows])
        print(f"\n== {a.sweep} bộ dữ liệu sinh thêm × 3 ứng viên = {len(rows)} khoảng")
        interior = (arr[:, 0] > 0.0) & (arr[:, 0] < 1.0)
        for label, m in (("tất cả", np.ones(len(arr), bool)), ("tỷ lệ thành công trong (0,1)", interior)):
            a_ = arr[m]
            a_ = a_[a_[:, 2] > 0]  # bỏ khoảng episode rộng 0 (tỷ lệ thành công đúng 0 % hoặc 100 %) để tỷ số có nghĩa
            if len(a_) == 0:
                continue
            ratio = a_[:, 3] / a_[:, 2]
            print(f"{label:<30} n={len(a_):>3}  rộng TB: Wilson {a_[:,1].mean():.3f} | Episode {a_[:,2].mean():.3f} | "
                  f"Cluster {a_[:,3].mean():.3f}  | cluster/episode: TB {ratio.mean():.2f}, "
                  f"trung vị {np.median(ratio):.2f}, cụm>=episode ở {np.mean(a_[:,3] >= a_[:,2] - 1e-12)*100:.0f}% khoảng")
        print("\nTheo ứng viên (cluster/episode, trung vị):")
        for name in ("v1", "v2_monolith", "v2_staged_patch"):
            a_ = np.array([[r[1], r[3], r[4]] for r in rows if r[0] == name])
            print(f"  {name:<16} tỷ lệ TB={a_[:,0].mean():.3f}  episode={a_[:,1].mean():.3f}  cluster={a_[:,2].mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
