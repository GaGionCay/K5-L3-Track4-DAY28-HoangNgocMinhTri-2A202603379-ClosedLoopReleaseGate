"""B3 · Quét nhiều seed dữ liệu (proxy cho H1–H5 ẩn) để phát hiện hard-code và ngoại lệ.

Với mỗi seed: sinh gói dữ liệu bằng data/generate.py vào thư mục tạm, rồi chạy `python run.py all --data <gói>`
trong MỘT BẢN SAO TẠM của repo (lib/, starter/, run.py, data/generate.py) nên `results/`, `MSHV.txt` và
`run_status.json` của repo chính không bị đụng tới (script tự băm results/ trước và sau để chứng minh).

Chạy:  .\\.venv\\Scripts\\python stretch\\robustness_sweep.py [--seeds 20]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from _common import LAB, scratch_dir
import generate  # data/generate.py


def results_fingerprint() -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((LAB / "results").glob("*")) if p.is_file()}


def make_workspace(root: Path) -> Path:
    ws = root / "ws"
    (ws / "data").mkdir(parents=True)
    (ws / "results").mkdir()
    (ws / "submission").mkdir()
    shutil.copy2(LAB / "run.py", ws / "run.py")
    shutil.copy2(LAB / "data" / "generate.py", ws / "data" / "generate.py")
    shutil.copy2(LAB / "pyproject.toml", ws / "pyproject.toml")
    shutil.copytree(LAB / "lib", ws / "lib", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(LAB / "starter", ws / "starter", ignore=shutil.ignore_patterns("__pycache__"))
    (ws / "MSHV.txt").write_text("SWEEP0000\n", encoding="utf-8")
    return ws


def load(ws: Path, name: str) -> dict:
    return json.loads((ws / "results" / name).read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    before = results_fingerprint()
    root = scratch_dir("sweep_")
    rows, errors = [], []
    try:
        ws = make_workspace(root)
        for seed in range(1, a.seeds + 1):
            variant = generate.variant_from_seed(seed)
            data_dir = root / "packs" / f"seed_{seed}"
            generate.generate(data_dir, variant, seed, f"SW{seed}")
            proc = subprocess.run([sys.executable, "run.py", "all", "--data", str(data_dir)], cwd=ws,
                                  capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                errors.append((seed, (proc.stdout + proc.stderr)[-400:]))
                continue
            c1, c2, c4, c5 = (load(ws, f) for f in ("cp1_replay.json", "cp2_open_vs_closed.json", "cp4_diagnosis.json", "cp5_release_gate.json"))
            cands = c5["candidates"]
            rows.append({
                "seed": seed,
                "truth_bottleneck": variant["primary_bottleneck"],
                "oracle": c4["oracle_substitution"]["top_bottleneck"],
                "oracle_gains": c4["oracle_substitution"]["gains"],
                "missing_truth": variant["missing_manifest_key"],
                "missing_found": c1["incomplete_manifest_check"]["missing"],
                "regressed": c1["perception_slice_diff"]["regressed_slices"],
                "drop_v2": c1["v2_frame_drop_rate"],
                "ol_win": c2["ranking_comparison"]["open_loop_winner"],
                "cl_win": c2["ranking_comparison"]["closed_loop_winner"],
                "rho": c2["ranking_comparison"]["spearman_goodness_corr"],
                "wilson_v1": c4["v1_wilson_95"], "wilson_mono": c4["v2_monolith_wilson_95"], "wilson_patch": c4["v2_patched_wilson_95"],
                "decisions": {k: v["gate"]["decision"] for k, v in cands.items()},
                "selected": c5["release_plan"]["selected_candidate"],
                "action": c5["release_plan"]["action"],
                "shield": (c5["safety_shield_tuning"]["shield_ttc_s"], c5["safety_shield_tuning"]["shield_brake"],
                           c5["safety_shield_heldout_eval"]["collision_rate"]),
                "curve_drop": c5["latency_stress_curve"]["v2_unpatched_drop_0_to_200ms"],
            })
    finally:
        shutil.rmtree(root, ignore_errors=True)

    after = results_fingerprint()
    print(f"== {len(rows)}/{a.seeds} seed chạy xong, {len(errors)} lỗi")
    for seed, tail in errors:
        print(f"  seed {seed} LỖI: {tail!r}")
    print(f"{'seed':>4} {'đúng':>10} {'oracle':>10} {'gain(percep/plan/delay)':>26} {'mất khoá':>11} {'lát cắt tụt':>14} "
          f"{'rớt khung':>9} {'rho':>5} {'CL thắng':>13}  quyết định mono/dagger/patch → chọn")
    for r in rows:
        g = r["oracle_gains"]
        d = r["decisions"]
        print(f"{r['seed']:>4} {r['truth_bottleneck']:>10} {r['oracle']:>10} "
              f"{g['perception']:>+8.2f}/{g['planner']:>+5.2f}/{g['delay']:>+5.2f}   {'+'.join(r['missing_found']):>11} "
              f"{'+'.join(r['regressed']) or '-':>14} {r['drop_v2']:>9.3f} {r['rho']:>5.2f} {r['cl_win']:>13}  "
              f"{d['v2_monolith'][:4]}/{d['v2_dagger_only'][:4]}/{d['v2_staged_patch'][:4]} → {r['selected']}")
    if rows:
        agree = sum(r["oracle"] == r["truth_bottleneck"] for r in rows)
        miss = sum(r["missing_found"] == [r["missing_truth"]] for r in rows)
        print(f"\nNút thắt Oracle khớp nhãn sinh dữ liệu: {agree}/{len(rows)}  | phân bố oracle: {dict(Counter(r['oracle'] for r in rows))}")
        print(f"Trường thiếu trong manifest tìm đúng: {miss}/{len(rows)}  | phân bố: {dict(Counter(tuple(r['missing_found']) for r in rows))}")
        print(f"Quyết định từng ứng viên: " + "; ".join(
            f"{n}={dict(Counter(r['decisions'][n] for r in rows))}" for n in ("v2_monolith", "v2_dagger_only", "v2_staged_patch")))
        print(f"Phương án chọn: {dict(Counter(r['selected'] for r in rows))} | hành động: {dict(Counter(r['action'] for r in rows))}")
        print(f"Winner vòng kín: {dict(Counter(r['cl_win'] for r in rows))} | winner vòng hở: {dict(Counter(r['ol_win'] for r in rows))}")
        rhos = [r["rho"] for r in rows]
        print(f"Spearman: min {min(rhos):.2f}, max {max(rhos):.2f}, các giá trị khác nhau: {len(set(rhos))}")
        print(f"Lát cắt tụt: {dict(Counter(tuple(r['regressed']) for r in rows))}")
        print(f"Wilson v2_staged_patch cận dưới: min {min(r['wilson_patch'][0] for r in rows):.3f}, max {max(r['wilson_patch'][0] for r in rows):.3f}; "
              f"v2_monolith: min {min(r['wilson_mono'][0] for r in rows):.3f}, max {max(r['wilson_mono'][0] for r in rows):.3f}")
        print(f"Mức giảm 0→200 ms (v2 chưa vá): {sorted(set(round(r['curve_drop'], 3) for r in rows))}")
        print(f"Lá chắn (ttc, brake, va chạm held-out): {dict(Counter(r['shield'] for r in rows))}")
    print(f"\nresults/ của repo chính không đổi: {before == after}")
    return 1 if errors or before != after else 0


if __name__ == "__main__":
    raise SystemExit(main())
