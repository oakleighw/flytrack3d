"""Re-time the inference speed of already-evaluated detectors under controlled conditions.

From the IDE: edit the SETTINGS block below and press Run (or F5).
From the command line, flags override the settings:
    python pipeline/step5_evaluation/main_benchmark_speed.py
    python pipeline/step5_evaluation/main_benchmark_speed.py --frames 100 --rounds 1
    python pipeline/step5_evaluation/main_benchmark_speed.py --models yolo11s_test_set:yolo_s_11_base_sahi
    python pipeline/step5_evaluation/main_benchmark_speed.py --strict --run-name speed_ds1_table2
    python pipeline/step5_evaluation/main_benchmark_speed.py --device cuda:1   # the GPU not driving the desktop

Close other GPU jobs (training, evaluation) first. Each model is "<evaluation run folder>:<model name>";
its exact settings are read from that run's saved prediction_params.json. See detection/speed_benchmark.py.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # the repository root
sys.path.insert(0, str(ROOT))                # so the project packages import when this file is run directly

from detection.speed_benchmark import run_benchmark  # noqa: E402

# ============================================================================ SETTINGS
OUTPUT_ROOT = ROOT / "output"   # where the evaluation run folders are; results go to output/speed_benchmark_<datetime>/
MODELS = [                      # (evaluation run folder, model name): the DS1 models of Table 2
    ("yolo11s_test_set", "yolo_s_11_base_sahi"),
    ("yolo12s_test_set", "yolo_s_12_base_sahi"),
    ("rtdetr_fixed_lr_test_set", "rtdetrv2_r18_fixed_lr_best_sahi"),
    ("dino_fixed_lr_test_set", "dino_r50_fixed_lr_best_sahi"),
]
N_FRAMES = 200       # timed frames per model per round, evenly spaced over the test set
WARMUP = 20          # untimed frames run first (CUDA init, cuDNN autotune, worker start-up)
ROUNDS = 2           # repeat the set, reversing the order each round, to expose drift in machine load
UTIL_LIMIT = 50.0    # % GPU utilisation (median) before a model that counts as "not idle". A GPU driving a
                     # monitor reads 5-30% with nothing running, so other compute processes are the main check
STRICT = False       # True = stop if the machine isn't idle, rather than warn
DEVICE = None        # e.g. "cuda:1" to run every model on another GPU; None = the device each evaluation used
RUN_NAME = None      # results folder name under OUTPUT_ROOT; None = speed_benchmark_<datetime>
# =====================================================================================


def parse_model(s: str) -> tuple[str, str]:
    run, sep, model = s.partition(":")
    if not sep or not run or not model:
        raise argparse.ArgumentTypeError(f"expected <run folder>:<model name>, got '{s}'")
    return run, model


def main():
    p = argparse.ArgumentParser(description="Controlled inference-speed benchmark of evaluated detectors.")
    p.add_argument("--output-root", default=str(OUTPUT_ROOT))
    p.add_argument("--models", nargs="+", type=parse_model, default=MODELS,
                   help="<evaluation run folder>:<model name> pairs.")
    p.add_argument("--frames", type=int, default=N_FRAMES)
    p.add_argument("--warmup", type=int, default=WARMUP)
    p.add_argument("--rounds", type=int, default=ROUNDS)
    p.add_argument("--util-limit", type=float, default=UTIL_LIMIT)
    p.add_argument("--strict", action=argparse.BooleanOptionalAction, default=STRICT,
                   help="Stop if another GPU process or high load is seen before a model.")
    p.add_argument("--device", default=DEVICE, help='Run every model on this device, e.g. "cuda:1".')
    p.add_argument("--run-name", default=RUN_NAME)
    p.add_argument("--save-root", default=None, help="Where to write results (default: --output-root).")
    a = p.parse_args()
    run_benchmark(a.models, Path(a.output_root), n_frames=a.frames, warmup=a.warmup, rounds=a.rounds,
                  util_limit=a.util_limit, strict=a.strict, run_name=a.run_name,
                  save_root=Path(a.save_root) if a.save_root else None, device=a.device)


if __name__ == "__main__":
    main()
