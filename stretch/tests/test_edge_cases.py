"""Kiểm thử ca biên và bất biến cho 5 tệp starter (nằm ngoài tests/ vì tests/ bị đóng băng).

Chạy:  .\\.venv\\Scripts\\python -m pytest stretch/tests -m stretch -q
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from starter import diagnosis, open_vs_closed, release_gate, replay, scenarios

pytestmark = pytest.mark.stretch


# ----------------------------------------------------------------------------- CP1 · replay
class TestReplay:
    def test_drop_rate_empty_and_extremes(self):
        assert replay.realtime_drop_rate(np.array([])) == 0.0
        assert replay.realtime_drop_rate(np.array([50.0, 60.0])) == 1.0
        assert replay.realtime_drop_rate(np.array([10.0, 20.0])) == 0.0

    def test_drop_rate_threshold_is_strict(self):
        # đúng bằng ngân sách thì KHÔNG bị tính rớt; trung bình thấp vẫn không che khung vượt
        assert replay.realtime_drop_rate(np.array([33.3, 33.3]), budget_ms=33.3) == 0.0
        assert replay.realtime_drop_rate(np.array([1.0] * 9 + [99.0])) == pytest.approx(0.1)

    def test_manifest_none_blank_and_zero(self):
        full = {k: "x" for k in replay.REQUIRED_MANIFEST_KEYS}
        assert replay.validate_manifest(full) == {"valid": True, "missing": []}
        assert replay.validate_manifest({**full, "seed": 0})["valid"] is True  # 0 hợp lệ, không phải "thiếu"
        out = replay.validate_manifest({**full, "calib_id": None, "run_id": "   ", "seed": "\t"})
        assert out["missing"] == ["run_id", "calib_id", "seed"]  # đúng thứ tự REQUIRED_MANIFEST_KEYS
        assert replay.validate_manifest({})["missing"] == list(replay.REQUIRED_MANIFEST_KEYS)

    def test_compare_outputs_edges(self):
        assert replay.compare_replay_outputs(np.array([]), np.array([])) == {
            "within_tol": True, "max_abs_diff": 0.0, "mismatch_ratio": 0.0}
        with pytest.raises(ValueError):
            replay.compare_replay_outputs(np.zeros(3), np.zeros(4))
        out = replay.compare_replay_outputs(np.array([0.0, 1.0]), np.array([0.5, 1.0]), atol=0.5)
        assert out["within_tol"] is True and out["mismatch_ratio"] == 0.0  # |diff| == atol vẫn đạt
        out = replay.compare_replay_outputs(np.array([0.0, 1.0]), np.array([0.75, 1.0]), atol=0.5)
        assert out["within_tol"] is False and out["mismatch_ratio"] == 0.5 and out["max_abs_diff"] == 0.75
        assert type(out["within_tol"]) is bool and type(out["max_abs_diff"]) is float

    def test_slice_diff_shared_keys_and_threshold(self):
        v1 = {"a": 0.5, "b": 0.75, "only_v1": 0.1}
        v2 = {"a": 0.25, "b": 0.75, "only_v2": 0.9}
        d = replay.perception_slice_diff(v1, v2, max_regression=0.25)
        assert set(d["deltas"]) == {"a", "b"}
        assert d["regressed_slices"] == []  # delta == -ngưỡng chưa phải tụt quá ngưỡng
        assert replay.perception_slice_diff(v1, v2, max_regression=0.2)["regressed_slices"] == ["a"]
        assert d["min_delta"] == -0.25 and d["mean_delta"] == -0.125
        empty = replay.perception_slice_diff({"x": 1.0}, {"y": 1.0})
        assert empty["deltas"] == {} and empty["regressed_slices"] == []


# ----------------------------------------------------------------------------- CP2 · open vs closed
class TestOpenVsClosed:
    def test_collision_is_exactly_zero(self):
        assert open_vs_closed.closed_loop_score({"progress": 1.0, "collided": True}) == 0.0
        assert open_vs_closed.closed_loop_score({"progress": 1.0, "collided": True, "near_misses": 3}) == 0.0

    def test_score_clips_and_multiplies(self):
        assert open_vs_closed.closed_loop_score({"progress": 1.7}) == 1.0
        assert open_vs_closed.closed_loop_score({"progress": -1.0}) == 0.0
        s = open_vs_closed.closed_loop_score({"progress": 1.0, "stop_line_violations": 1, "near_misses": 1, "hard_brakes": 1})
        assert s == pytest.approx(0.7 * 0.8 * 0.9)

    def test_ade_shapes(self):
        with pytest.raises(ValueError):
            open_vs_closed.open_loop_ade(np.zeros((2, 3)), np.zeros((2, 4)))
        p = np.zeros((1, 2, 2))
        g = np.array([[[3.0, 4.0], [0.0, 0.0]]])
        assert open_vs_closed.open_loop_ade(p, g) == pytest.approx(2.5)  # chuẩn Euclid theo trục cuối
        assert open_vs_closed.open_loop_ade(np.zeros((0, 3)), np.zeros((0, 3))) == 0.0

    def test_spearman_direction_and_degenerate(self):
        l2 = {"a": 1.0, "b": 2.0, "c": 3.0}
        same_order = open_vs_closed.rank_reversal_summary(l2, {"a": 0.9, "b": 0.5, "c": 0.1})
        assert same_order["spearman_goodness_corr"] == pytest.approx(1.0) and same_order["winner_reversed"] is False
        flipped = open_vs_closed.rank_reversal_summary(l2, {"a": 0.1, "b": 0.5, "c": 0.9})
        assert flipped["spearman_goodness_corr"] == pytest.approx(-1.0) and flipped["winner_reversed"] is True
        flat = open_vs_closed.rank_reversal_summary(l2, {"a": 0.5, "b": 0.5, "c": 0.5})
        assert flat["spearman_goodness_corr"] == 0.0  # phương sai hạng bằng 0, không chia cho 0

    def test_ties_break_alphabetically(self):
        out = open_vs_closed.rank_reversal_summary({"b": 1.0, "a": 1.0, "c": 2.0}, {"c": 0.5, "a": 0.5, "b": 0.5})
        assert out["open_loop_ranking"] == ["a", "b", "c"]
        assert out["closed_loop_ranking"] == ["a", "b", "c"]


# ----------------------------------------------------------------------------- CP3 · scenarios
class TestScenarios:
    def test_min_ttc_edges(self):
        assert math.isinf(scenarios.min_ttc(np.array([]), np.array([]), np.array([])))
        assert scenarios.min_ttc(np.array([0.0]), np.array([0.0]), np.array([0.0])) == 0.0
        assert scenarios.min_ttc(np.array([2.0, -0.5]), np.array([1.0, 1.0]), np.array([2.0, 2.0])) == 0.0  # gap<=0 ưu tiên cả khi không áp sát
        assert math.isinf(scenarios.min_ttc(np.array([2.0]), np.array([1.0]), np.array([1.0])))
        assert math.isinf(scenarios.min_ttc(np.array([2.0]), np.array([1.000001]), np.array([1.0])))  # v_close == 1e-6: chưa tính áp sát
        assert scenarios.min_ttc(np.array([1.0, 6.0]), np.array([1.0, 3.0]), np.array([1.0, 0.0])) == pytest.approx(2.0)

    def test_coverage_edges(self):
        gb, sb = np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])
        empty = scenarios.scenario_grid_coverage(np.empty((0, 2)), gb, sb)
        assert empty["covered_cells"] == 0 and empty["total_cells"] == 4 and empty["coverage_ratio"] == 0.0
        pts = np.array([[2.0, 2.0], [0.5, 0.5], [0.6, 0.4], [9.0, 9.0], [-1.0, 0.5]])  # biên phải tính vào ô cuối; ngoài lưới bị bỏ
        out = scenarios.scenario_grid_coverage(pts, gb, sb)
        assert out["covered_cells"] == 2 and out["empty_cells"] == 2 and out["coverage_ratio"] == 0.5

    def test_compare_agent_modes_empty_and_counts(self):
        z = scenarios.compare_agent_modes([], [])
        assert z["n_episodes"] == 0 and z["false_rear_collisions_removed"] == 0
        rep = [{"collided": True, "rear_collision": True}, {"collided": True, "rear_collision": False}, {"collided": False}]
        rea = [{"collided": False, "rear_collision": False}] * 3
        out = scenarios.compare_agent_modes(rep, rea)
        assert (out["replay_total_collisions"], out["replay_rear_collisions"], out["false_rear_collisions_removed"]) == (2, 1, 1)

    @pytest.mark.parametrize("row,expected", [
        ([0, 0, 0, 0], 1.5), ([1, 0, 0, 0], 2.0), ([1, 0, 1, 0], 3.0),  # an toàn rải rác không phải biên
        ([0, 1, 0, 0], 2.5), ([0, 0, 0, 1], math.inf), ([1, 1, 1, 1], math.inf),
    ])
    def test_failure_boundary_needs_all_larger_gaps_safe(self, row, expected):
        gaps = np.array([1.5, 2.0, 2.5, 3.0])
        lookup = dict(zip(gaps.tolist(), row))

        def fake(planner, sc, extra_delay_s=0.0):
            return {"collided": bool(lookup[sc["gap_cut"]])}

        out = scenarios.find_failure_boundary("p", gaps, np.array([0.0]), fake)
        assert out["critical_gaps"][0] == expected
        assert out["crash_rate"] == pytest.approx(sum(row) / 4)


# ----------------------------------------------------------------------------- CP4 · diagnosis
class TestDiagnosis:
    def test_rule_of_three(self):
        assert diagnosis.rule_of_three_upper_bound(1) == pytest.approx(0.95)
        for bad in (0, -3):
            with pytest.raises(ValueError):
                diagnosis.rule_of_three_upper_bound(bad)
        vals = [diagnosis.rule_of_three_upper_bound(n) for n in (10, 30, 100, 299)]
        assert vals == sorted(vals, reverse=True)  # càng nhiều lượt cận càng chặt
        assert diagnosis.rule_of_three_upper_bound(299) < 0.01 <= diagnosis.rule_of_three_upper_bound(298)  # cần ≥ 299 lượt cho < 1 %

    def test_wilson_boundaries_and_errors(self):
        lo0, hi0 = diagnosis.wilson_interval(0, 30)
        lo1, hi1 = diagnosis.wilson_interval(30, 30)
        assert lo0 == 0.0 and hi0 > 0.0 and hi1 == 1.0 and lo1 < 1.0  # k=0 hoặc k=n vẫn còn bất định
        for k, n in ((1, 0), (-1, 5), (6, 5), (0, -2)):
            with pytest.raises(ValueError):
                diagnosis.wilson_interval(k, n)

    def test_wilson_invariants_over_grid(self):
        for n in range(1, 41):
            prev = (-1.0, -1.0)
            for k in range(n + 1):
                lo, hi = diagnosis.wilson_interval(k, n)
                eps = 1e-12  # k=n cho hi = 0,9999999999999999 do làm tròn số thực, về mặt toán học bằng đúng 1
                assert 0.0 <= lo <= k / n + eps and k / n - eps <= hi <= 1.0 + eps
                assert lo >= prev[0] - 1e-12 and hi >= prev[1] - 1e-12  # đơn điệu theo k
                prev = (lo, hi)

    def test_paired_diff(self):
        out = diagnosis.paired_rollout_diff(np.array([], dtype=bool), np.array([], dtype=bool))
        assert out["n_pairs"] == 0 and out["net_gain_rate"] == 0.0
        with pytest.raises(ValueError):
            diagnosis.paired_rollout_diff(np.ones(3, bool), np.ones(4, bool))
        a = np.array([1, 1, 0, 0, 1], bool)
        b = np.array([1, 0, 1, 0, 0], bool)
        r = diagnosis.paired_rollout_diff(a, b)
        assert r["both_pass"] + r["v1_only"] + r["v2_only"] + r["both_fail"] == r["n_pairs"] == 5
        assert (r["v1_only"], r["v2_only"], r["discordant_pairs"]) == (2, 1, 3)
        assert r["net_gain_rate"] == pytest.approx(-0.2)

    def test_bootstrap_determinism_and_degenerate(self):
        ep = np.array([1, 1, 0, 1, 0, 1, 1, 1], float)
        cid = np.repeat(np.arange(4), 2)
        assert diagnosis.scene_cluster_bootstrap_ci(ep, cid, n_boot=200, seed=7) == diagnosis.scene_cluster_bootstrap_ci(ep, cid, n_boot=200, seed=7)
        big = np.random.default_rng(3).random(120) < 0.7  # nhiều cụm hơn để phân vị bootstrap không trùng nhau ngẫu nhiên
        big_cid = np.repeat(np.arange(30), 4)
        assert diagnosis.scene_cluster_bootstrap_ci(big.astype(float), big_cid, n_boot=300, seed=7) != \
            diagnosis.scene_cluster_bootstrap_ci(big.astype(float), big_cid, n_boot=300, seed=8)
        lo, hi = diagnosis.scene_cluster_bootstrap_ci(ep, cid, n_boot=300, seed=1)
        assert 0.0 <= lo <= hi <= 1.0
        assert diagnosis.scene_cluster_bootstrap_ci(np.ones(6), np.repeat([0, 1, 2], 2), n_boot=50) == (1.0, 1.0)
        one = diagnosis.scene_cluster_bootstrap_ci(np.array([1.0, 0.0]), np.array([5, 5]), n_boot=50)  # một cụm duy nhất: không có biến thiên
        assert one == (0.5, 0.5)
        with pytest.raises(ValueError):
            diagnosis.scene_cluster_bootstrap_ci(np.ones(3), np.ones(4))

    def test_oracle_ties_and_stable_order(self):
        a = diagnosis.oracle_bottleneck_attribution(0.5, {"zeta": 0.7, "alpha": 0.7 + 1e-13, "mid": 0.6})
        assert a["top_bottleneck"] == "alpha" and list(a["gains"])[:1] == ["alpha"]
        rates = {"x": 0.9, "y": 0.6, "z": 0.75, "w": 0.4}
        o1 = diagnosis.oracle_bottleneck_attribution(0.5, rates)
        o2 = diagnosis.oracle_bottleneck_attribution(0.5, dict(reversed(list(rates.items()))))  # thứ tự chèn dict khác nhau
        assert list(o1["gains"]) == list(o2["gains"]) == ["x", "z", "y", "w"]
        assert o1["top_gain"] == pytest.approx(0.4) and o1["gains"]["w"] < 0  # mức tăng âm vẫn được giữ nguyên
        with pytest.raises(ValueError):
            diagnosis.oracle_bottleneck_attribution(0.5, {})


# ----------------------------------------------------------------------------- CP5 · release gate
TH = {"max_frame_drop_rate": 0.5, "max_slice_regression": 0.25, "min_wilson_low": 0.75, "max_grid_crash_rate": 0.25,
      "min_stress_200ms_success": 0.5, "rollback_slice_delta": -0.5, "rollback_crash_rate": 0.75}
EV = {"manifest_valid": True, "replay_within_tol": True, "frame_drop_rate": 0.25, "min_slice_delta": 0.0,
      "closed_loop_wilson_low": 0.875, "reactive_grid_crash_rate": 0.0, "stress_200ms_success": 0.875}


class TestReleaseGate:
    def test_drop_sign(self):
        assert release_gate.stress_degradation_drop(0.5, 0.5) == 0.0
        assert release_gate.stress_degradation_drop(0.5, 0.75) == pytest.approx(-0.25)

    def test_gate_boundaries_are_inclusive(self):
        ev = {**EV, "frame_drop_rate": 0.5, "min_slice_delta": -0.25, "closed_loop_wilson_low": 0.75,
              "reactive_grid_crash_rate": 0.25, "stress_200ms_success": 0.5}
        r = release_gate.evaluate_release_gate(ev, TH)
        assert r["decision"] == "PROMOTE" and r["failed_rules"] == []

    def test_rollback_precedence_and_strictness(self):
        both = {**EV, "reactive_grid_crash_rate": 0.9, "closed_loop_wilson_low": 0.1}
        r = release_gate.evaluate_release_gate(both, TH)
        assert r["decision"] == "ROLLBACK" and r["passed_all"] is False
        at_edge = {**EV, "reactive_grid_crash_rate": 0.75}  # đúng bằng ngưỡng rollback thì chưa rollback (so sánh ">")
        assert release_gate.evaluate_release_gate(at_edge, TH)["decision"] == "HOLD"
        slice_rb = {**EV, "min_slice_delta": -0.5}
        assert release_gate.evaluate_release_gate(slice_rb, TH)["decision"] == "HOLD"  # đúng bằng ngưỡng ("<")
        assert release_gate.evaluate_release_gate({**EV, "min_slice_delta": -0.51}, TH)["decision"] == "ROLLBACK"

    def test_failed_rules_ordered_and_flags_are_bool(self):
        r = release_gate.evaluate_release_gate({**EV, "manifest_valid": False, "stress_200ms_success": 0.0, "frame_drop_rate": 0.9}, TH)
        assert r["failed_rules"] == ["R1_replay_reproducible", "R2_realtime_latency", "R6_latency_robustness"]
        assert all(type(v) is bool for v in r["rules"].values())

    def test_plan_ties_and_no_promote(self):
        promo = {"decision": "PROMOTE"}
        tied = {"zz": {"gate": promo, "closed_loop_wilson_low": 0.9},
                "aa": {"gate": promo, "closed_loop_wilson_low": 0.9 + 1e-13},
                "mm": {"gate": {"decision": "HOLD"}, "closed_loop_wilson_low": 0.99}}
        plan = release_gate.choose_release_plan(tied)
        assert plan["selected_candidate"] == "aa" and plan["action"] == "PROMOTE"
        assert plan["promoted_candidates"] == ["aa", "zz"] and plan["blocked_candidates"] == ["mm"]
        none = release_gate.choose_release_plan({"a": {"gate": {"decision": "ROLLBACK"}, "closed_loop_wilson_low": 1.0}})
        assert (none["selected_candidate"], none["action"], none["promoted_candidates"]) == ("keep_v1", "HOLD_ALL", [])
        assert release_gate.choose_release_plan({})["selected_candidate"] == "keep_v1"

    def test_plan_does_not_hardcode_names(self):
        plan = release_gate.choose_release_plan({"brand_new": {"gate": {"decision": "PROMOTE"}, "closed_loop_wilson_low": 0.1}})
        assert plan["selected_candidate"] == "brand_new"

    def test_shield_tuning_uses_contract_and_prefers_first_on_ties(self):
        seen = []

        def flat(planner, sc, follower_mode=None, shield_ttc_s=None, shield_brake=None, **kw):
            assert planner == "PercMLP" and follower_mode == "reactive"
            seen.append((shield_ttc_s, shield_brake))
            return {"collided": False, "progress": 1.0, "near_misses": 0, "hard_brakes": 0}

        out = release_gate.tune_safety_shield([{"x": 1}, {"x": 2}], flat)
        assert (out["shield_ttc_s"], out["shield_brake"]) == (0.8, 1.6)  # hoà hoàn toàn: giữ cặp đầu tiên
        assert seen[0] == (0.8, 1.6) and len(seen) == 15 * 2
        assert set(out) == {"shield_ttc_s", "shield_brake", "tuning_collision_rate", "tuning_mean_score"}

        def crash_unless_big(planner, sc, follower_mode=None, shield_ttc_s=None, shield_brake=None, **kw):
            hard = int(shield_brake > 2.1)
            return {"collided": shield_ttc_s < 1.8, "progress": 1.0, "near_misses": 0, "hard_brakes": hard}

        out = release_gate.tune_safety_shield([{"x": 1}], crash_unless_big)
        assert (out["shield_ttc_s"], out["shield_brake"]) == (1.8, 1.6)  # va chạm thấp nhất trước, rồi điểm cao (ít phanh gắt) nhất
        assert out["tuning_collision_rate"] == 0.0 and out["tuning_mean_score"] == 1.0
        with pytest.raises(ValueError):
            release_gate.tune_safety_shield([], flat)

    def test_safe_policy_contract(self):
        rng = np.random.default_rng(0)
        for _ in range(300):
            obs = {"v_ego": rng.uniform(0, 2.5), "v_cruise": 1.65, "obs_gap": None if rng.random() < 0.3 else rng.uniform(-1, 6),
                   "obs_v_lead": None if rng.random() < 0.3 else rng.uniform(0, 1), "obs_age_s": rng.uniform(0, 1.0),
                   "est_delay_s": rng.uniform(0, 0.6), "road_wet": bool(rng.random() < 0.5), "base_perc_cmd": 0.0}
            a = release_gate.safe_policy_action(obs)
            assert -2.4 <= a <= 1.0 and math.isfinite(a)
            assert a == release_gate.safe_policy_action(dict(obs))  # không trạng thái: cùng đầu vào, cùng đầu ra
        free = {"v_ego": 1.0, "v_cruise": 1.65, "obs_gap": None, "obs_v_lead": None, "obs_age_s": 0.0,
                "est_delay_s": 0.1, "road_wet": False, "base_perc_cmd": 0.0}
        assert release_gate.safe_policy_action(free) > 0.0  # đường trống: tăng tốc về hành trình
        blocked = {**free, "v_ego": 1.8, "obs_gap": 0.5, "obs_v_lead": None}
        assert release_gate.safe_policy_action(blocked) < -1.0  # vật cản sát, không rõ tốc độ: phải phanh mạnh
