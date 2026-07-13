from __future__ import annotations

import copy
import runpy
from pathlib import Path


ROOT = Path(__file__).parents[1]


def merge(override, base):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(value, result[key])
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: Path):
    namespace = {
        key: value
        for key, value in runpy.run_path(str(path)).items()
        if not key.startswith("__")
    }
    base_files = namespace.pop("_base_", [])
    if isinstance(base_files, str):
        base_files = [base_files]
    resolved = {}
    for base_file in base_files:
        resolved = merge(load_config((path.parent / base_file).resolve()), resolved)
    return merge(namespace, resolved)


def walk_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from walk_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from walk_strings(item)


def test_all_experiment_configs_resolve_without_private_paths():
    configs = sorted((ROOT / "configs").glob("**/*.py"))
    assert configs
    for path in configs:
        cfg = load_config(path)
        if "model" not in cfg:
            continue
        assert cfg["data_root"] in {"data/scannet", "data/s3dis"}
        for value in walk_strings(cfg):
            assert "/root/" not in value
            assert "autodl" not in value.lower()


def test_main_config_protocols():
    scannet_full = load_config(
        ROOT / "configs/scannet/scannet_oacnns_full.py"
    )
    scannet_bls = load_config(
        ROOT / "configs/scannet/scannet_bls_oacnns_r04.py"
    )
    s3dis_bls = load_config(
        ROOT / "configs/s3dis/s3dis_bls_oacnns_area5_r04.py"
    )

    assert scannet_full["batch_size"] == 8
    assert scannet_full["gradient_accumulation_steps"] == 2
    assert len(scannet_full["data"]["test"]["test_cfg"]["aug_transform"]) == 13
    assert scannet_bls["model"]["backbone"]["bls_ratio"] == 0.4
    assert scannet_bls["gradient_accumulation_steps"] == 1
    assert len(scannet_bls["data"]["test"]["test_cfg"]["aug_transform"]) == 5
    assert s3dis_bls["data"]["train"]["split"] == (
        "Area_1",
        "Area_2",
        "Area_3",
        "Area_4",
        "Area_6",
    )
    assert s3dis_bls["data"]["val"]["split"] == "Area_5"
    assert all(0 < value < 1 for value in s3dis_bls["scheduler"]["milestones"])


def test_ablation_and_ratio_overrides():
    ablations = {
        "scannet_bls_no_enhance.py": (True, False, "analytical"),
        "scannet_bls_no_mapper.py": (False, True, "analytical"),
        "scannet_bls_mlp_solver.py": (True, True, "mlp"),
    }
    for filename, expected in ablations.items():
        cfg = load_config(ROOT / "configs/scannet" / filename)
        backbone = cfg["model"]["backbone"]
        assert (
            backbone["use_mapper"],
            backbone["use_enhancement"],
            backbone["solver_type"],
        ) == expected

    expected_ratios = [0.0, 0.4, 0.6, 0.8, 1.0]
    ratio_paths = sorted((ROOT / "configs/scannet/ratio").glob("*.py"))
    actual_ratios = [
        load_config(path)["model"]["backbone"]["bls_ratio"]
        for path in ratio_paths
    ]
    assert actual_ratios == expected_ratios
