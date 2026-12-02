"""Run detector evaluation.

From the IDE: edit the SETTINGS block below and press Run (or F5).
From the command line, flags override the settings:
    python pipeline/step5_evaluation/main_evaluate2d.py --config other.json
    python pipeline/step5_evaluation/main_evaluate2d.py --models yolo_s_12_base_sahi yolo_s_11_p2_sahi
    python pipeline/step5_evaluation/main_evaluate2d.py --force-inference --video --no-track-plot
    python pipeline/step5_evaluation/main_evaluate2d.py --config configs/detection.batch.json
    python pipeline/step5_evaluation/main_evaluate2d.py --run-name rtdetr_fixed_lr_test_set   # output/<name>/
    python pipeline/step5_evaluation/main_evaluate2d.py --config output/<run>/config.json --cached-only \
        --models <model> --run-name <new name>   # re-score a saved run, no inference

Dataset types: a folder of images ("yolo_images"), one video ("video"), or a
folder of videos / frame folders paired with a folder of label folders
("batch"). See detection_source.example.json and detection_source.batch.example.json in configs/shared/.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # the repository root
sys.path.insert(0, str(ROOT))                # so the project packages import when this file is run directly

from common.config import load_config  # noqa: E402
from detection.evaluate_models import run_evaluation  # noqa: E402

# ============================================================================ SETTINGS
CONFIG_PATH = ROOT / "configs" / "detection.json"   # dataset, models, metric + visualisation settings
MODELS = None              # e.g. ["yolo_s_12_base_sahi"]; None = models with "enabled": true in config
FORCE_INFERENCE = False    # True = ignore cached predictions and re-run the detector
SAVE_VIDEO = False         # annotated MP4 per sequence (GT green, predictions magenta)
SAVE_TRACK_PLOT = True     # frame-sized PNG per sequence with GT vs predicted tracks
RUN_NAME = None            # results folder name under output_dir; None = run_<datetime>
CACHED_ONLY = False        # True = score saved predictions only (any run folder); stop rather than run inference
# =====================================================================================


def main():
    parser = argparse.ArgumentParser(description="Evaluate object detectors (COCO-style metrics).")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--models", nargs="+", default=MODELS,
                        help="Model names from config to run (overrides 'enabled').")
    parser.add_argument("--force-inference", action=argparse.BooleanOptionalAction, default=FORCE_INFERENCE,
                        help="Re-run inference even if cached predictions exist.")
    parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=SAVE_VIDEO,
                        help="Save annotated videos.")
    parser.add_argument("--track-plot", action=argparse.BooleanOptionalAction, default=SAVE_TRACK_PLOT,
                        help="Save GT vs prediction track plots.")
    parser.add_argument("--run-name", default=RUN_NAME,
                        help="Results folder name under output_dir (default run_<datetime>). "
                             "Refuses to run if the folder already exists.")
    parser.add_argument("--cached-only", action=argparse.BooleanOptionalAction, default=CACHED_ONLY,
                        help="Never run inference: reuse saved predictions from any run folder in output_dir "
                             "(named runs too) and stop with an error if one is missing.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.run_name:
        if Path(args.run_name).name != args.run_name:
            parser.error(f"--run-name must be a folder name, not a path: {args.run_name}")
        run_dir = Path(config.get("output_dir", "output")) / args.run_name
        if run_dir.exists():
            parser.error(f"{run_dir} already exists; pick another --run-name so its results aren't overwritten.")
    run_evaluation(config, force_inference=args.force_inference, only_models=args.models,
                   save_video=args.video, save_track_plot=args.track_plot, run_name=args.run_name,
                   cached_only=args.cached_only)


if __name__ == "__main__":
    main()
