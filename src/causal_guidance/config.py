"""Small configuration contract with explicit phase/resource boundaries."""
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    if config.get("active_phase") != 2:
        raise ValueError("Phase 3 is unavailable until the midterm snapshot and final protocol are frozen")
    if config.get("split", "dev") != "dev":
        raise ValueError("Phase 2 must not consume the final holdout")
    if config.get("allow_weight_updates", False):
        raise ValueError("This study forbids model training")
    if config.get("experiment") in ("native_smoke", "paired_diagnostic"):
        seeds = config.get("seeds", [])
        if len(seeds) != 1 or not isinstance(seeds[0], int):
            raise ValueError("The native smoke runner supports exactly one integer seed")
        if config["experiment"] == "native_smoke" and config.get("repetitions", 0) < 2:
            raise ValueError("Native smoke requires at least two repetitions")
        if not 0 < config.get("gpu_walltime_hours", 0) <= config.get("phase2_gpu_hours_cap", 0):
            raise ValueError("Native walltime must fit the explicit GPU-hour cap")
    storage = os.environ.get("PROJECT_STORAGE")
    if not storage and os.environ.get("SCRATCH"):
        storage = str(Path(os.environ["SCRATCH"]) / "cs689_causal_guidance")
    config["project_storage"] = storage
    config["config_path"] = str(path.relative_to(ROOT))
    root = config.get("results_root", "${PROJECT_STORAGE}/results/milestone2")
    config["results_root"] = root.replace("${PROJECT_STORAGE}", storage or "UNSET_PROJECT_STORAGE")
    return config
