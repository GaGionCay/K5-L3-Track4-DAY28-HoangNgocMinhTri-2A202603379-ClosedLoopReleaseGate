"""B5 · In ra các con số trong results/*.json theo đúng thứ tự các ô cần điền của submission/REPORT.md.

CHỈ ĐỌC: script không ghi bất kỳ tệp nào (không mở tệp ở chế độ ghi, không tạo thư mục).
Chạy:  .\\.venv\\Scripts\\python stretch\\report_numbers.py [--results results]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # tránh lỗi cp1252 khi in tiếng Việt trên Windows


def load(res: Path, name: str) -> dict:
    return json.loads((res / name).read_text(encoding="utf-8"))


def f(x, nd=3):
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return "∞" if (isinstance(x, float) and math.isinf(x)) or x >= 1e8 else f"{x:.{nd}f}"
    return str(x)


def rng(t, nd=3):
    return f"[{f(t[0], nd)}; {f(t[1], nd)}]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results"))
    res = Path(ap.parse_args().results)
    c1, c2, c3, c4, c5 = (load(res, n) for n in ("cp1_replay.json", "cp2_open_vs_closed.json", "cp3_scenarios.json",
                                                 "cp4_diagnosis.json", "cp5_release_gate.json"))
    print("## Mục 2 · CP1")
    print(f"  incomplete_manifest thiếu: {c1['incomplete_manifest_check']['missing']}")
    print(f"  độ trễ TB det-v2 = {f(c1['v2_mean_latency_ms'], 2)} ms (det-v1 = {f(c1['v1_mean_latency_ms'], 2)}); "
          f"v2_frame_drop_rate = {f(c1['v2_frame_drop_rate'], 4)} (v1 = {f(c1['v1_frame_drop_rate'], 4)})")
    sd = c1["perception_slice_diff"]
    print(f"  lát cắt tụt: {sd['regressed_slices']}; deltas: " + ", ".join(f"{k} {v:+.3f}" for k, v in sd["deltas"].items())
          + f"; min {sd['min_delta']:+.3f}, mean {sd['mean_delta']:+.4f}")
    g, b = c1["gpu_rerun_comparison"], c1["message_order_bug_comparison"]
    print(f"  replay GPU: within_tol={g['within_tol']}, max_abs_diff={g['max_abs_diff']}; lỗi thứ tự: within_tol={b['within_tol']}, "
          f"max_abs_diff={b['max_abs_diff']}, mismatch_ratio={b['mismatch_ratio']}")

    print("## Mục 3 · CP2")
    rc = c2["ranking_comparison"]
    print(f"  ADE vòng hở (m): " + ", ".join(f"{k} {f(v)}" for k, v in c2["open_loop_ade_m"].items()))
    print(f"  điểm vòng kín: " + ", ".join(f"{k} {f(v)}" for k, v in c2["closed_loop_mean_score"].items()))
    print(f"  tỷ lệ va chạm vòng kín: " + ", ".join(f"{k} {f(v, 3)}" for k, v in c2["closed_loop_crash_rate"].items()))
    print(f"  hạng 1 vòng hở = {rc['open_loop_winner']}; hạng 1 vòng kín = {rc['closed_loop_winner']}; "
          f"winner_reversed = {rc['winner_reversed']}; spearman_goodness_corr = {rc['spearman_goodness_corr']}")
    print(f"  xếp hạng hở: {rc['open_loop_ranking']}\n  xếp hạng kín: {rc['closed_loop_ranking']}")

    print("## Mục 4 · CP3")
    am, cov = c3["agent_mode_comparison"], c3["operating_domain_coverage"]
    print(f"  va chạm đuôi giả loại bỏ = {am['false_rear_collisions_removed']} (replay {am['replay_rear_collisions']}/{am['n_episodes']} → "
          f"reactive {am['reactive_rear_collisions']}); tổng va chạm replay {am['replay_total_collisions']}, reactive {am['reactive_total_collisions']}")
    print(f"  bao phủ = {cov['covered_cells']}/{cov['total_cells']} ô (coverage_ratio = {f(cov['coverage_ratio'], 2)}); "
          f"p10 min_ttc SafeRule = {f(c3['safe_rule_p10_min_ttc_s'], 2)} s")
    fb = c3["failure_boundary"]
    print(f"  lưới cắt ngang: PercMLP = {c3['cutin_grid_crash_rate']['PercMLP']}, PercMLP_plus = {c3['cutin_grid_crash_rate']['PercMLP_plus']}")
    print(f"  gap_crit theo trễ {fb['delays_ms']} ms: PercMLP {[f(x, 1) for x in fb['PercMLP_critical_gaps_m']]}, "
          f"PercMLP_plus {[f(x, 1) for x in fb['PercMLP_plus_critical_gaps_m']]}")

    print("## Mục 5 · CP4–CP5")
    pr = c4["paired_v1_vs_v2_patched"]
    print(f"  Wilson: v1 {rng(c4['v1_wilson_95'])} ({f(c4['v1_success_rate'], 3)}), v2_monolith {rng(c4['v2_monolith_wilson_95'])} "
          f"({f(c4['v2_monolith_success_rate'], 3)}), v2_staged_patch {rng(c4['v2_patched_wilson_95'])} ({f(c4['v2_patched_success_rate'], 3)})")
    print(f"  Scene-Cluster Bootstrap 95 % (v2_staged_patch): {rng(c4['v2_patched_cluster_bootstrap_95'])}")
    print(f"  discordant_pairs = {pr['discordant_pairs']} (v1_only {pr['v1_only']}, v2_only {pr['v2_only']}, both_pass {pr['both_pass']}, "
          f"both_fail {pr['both_fail']}), net_gain_rate = {f(pr['net_gain_rate'], 4)}")
    print(f"  p_max(0/30) = {f(c4['zero_crash_30_runs_pmax_95'], 4)}")
    orc = c4["oracle_substitution"]
    print(f"  Oracle: nút thắt #1 = {orc['top_bottleneck']} (+{f(orc['top_gain'])}); gains: " + ", ".join(f"{k} {v:+.3f}" for k, v in orc["gains"].items()))
    sh, he = c5["safety_shield_tuning"], c5["safety_shield_heldout_eval"]
    print(f"  Lá chắn: shield_ttc_s = {sh['shield_ttc_s']}, shield_brake = {sh['shield_brake']}; tuning: va chạm {sh['tuning_collision_rate']}, "
          f"điểm {f(sh['tuning_mean_score'])}; held-out: va chạm {he['collision_rate']}, điểm {f(he['mean_closed_loop_score'])}")
    print("  Cổng 6 quy tắc:")
    for name, c in c5["candidates"].items():
        ev = c["evidence"]
        print(f"    {name}: {c['gate']['decision']}, bị chặn = {c['gate']['failed_rules']}")
        print(f"      bằng chứng: drop {ev['frame_drop_rate']}, slice {ev['min_slice_delta']}, wilson_low {f(ev['closed_loop_wilson_low'])}, "
              f"grid_crash {ev['reactive_grid_crash_rate']}, stress200 {f(ev['stress_200ms_success'])}")
    rp = c5["release_plan"]
    print(f"  selected_candidate = {rp['selected_candidate']} (action = {rp['action']}); promoted {rp['promoted_candidates']}, blocked {rp['blocked_candidates']}")
    lc = c5["latency_stress_curve"]
    print(f"  latency_stress_curve @ {lc['delays_ms']} ms: v1 {[f(x) for x in lc['v1_success']]}, v2 chưa vá {[f(x) for x in lc['v2_unpatched_det']]}, "
          f"v2 đã vá {[f(x) for x in lc['v2_patched']]}; drop 0→200 ms = {lc['v2_unpatched_drop_0_to_200ms']}")
    flat = all(len(set(lc[k])) == 1 for k in ("v1_success", "v2_unpatched_det", "v2_patched"))
    print(f"  → đường cong {'PHẲNG' if flat else 'CÓ TỤT'} trong dải đã đo")
    cands = c5["candidates"]
    override = {n: (c["evidence"]["frame_drop_rate"], c["evidence"]["min_slice_delta"]) for n, c in cands.items()}
    base = (c1["v2_frame_drop_rate"], sd["min_delta"])
    print("  ⚠ ứng viên có R2/R3 KHÁC số đo CP1 (nhiều khả năng là giá trị `*_override` trong candidates.json, không phải số đo): "
          + (", ".join(n for n, v in override.items() if v != base) or "không có"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
