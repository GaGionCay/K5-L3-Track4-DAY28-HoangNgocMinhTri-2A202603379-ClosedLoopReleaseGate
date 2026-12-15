"""Hàm dùng chung cho các script trong stretch/ (không sửa lib/, run.py hay starter/)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
for _p in (LAB, LAB / "data"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from lib import sim  # noqa: E402
from lib.io import load_pack  # noqa: E402


def scenario_list(pack) -> list[dict]:
    S = pack.scenarios
    return [
        {"v_init": float(S["v_init"][i]), "t_cut": float(S["t_cut"][i]), "gap_cut": float(S["gap_cut"][i]),
         "v_lead": float(S["v_lead"][i]), "gap_rear": float(S["gap_rear"][i])}
        for i in range(len(S["v_init"]))
    ]


def candidate_passes(pack) -> dict[str, np.ndarray]:
    """Kết quả đạt/trượt từng kịch bản của v1, v2 nguyên khối và v2 đã vá (đúng cách `run.py all` / CP4 tính)."""
    S, sc = pack.scenarios, scenario_list(pack)
    n = len(sc)

    def run(planner, delay_key, missed_key):
        return np.array([
            sim.run_episode(planner, sc[i], det_detect_delay_s=float(S[delay_key][i]), det_missed=bool(S[missed_key][i]))["success"]
            for i in range(n)
        ], dtype=bool)

    return {
        "v1": run("SafeRule", "v1_delay", "v1_missed"),
        "v2_monolith": run("PercMLP", "v2_delay", "v2_missed"),
        "v2_staged_patch": run("PercMLP_plus", "v2_patched_delay", "v2_patched_missed"),
    }


def generated_pack(seed: int, root: Path):
    """Sinh một gói dữ liệu từ `seed` vào `root/seed_<seed>` bằng data/generate.py (không đụng MSHV.txt) và nạp lại."""
    import generate  # data/generate.py

    out = Path(root) / f"seed_{seed}"
    generate.generate(out, generate.variant_from_seed(seed), seed, f"SW{seed}")
    return load_pack(out)


def scratch_dir(prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))
