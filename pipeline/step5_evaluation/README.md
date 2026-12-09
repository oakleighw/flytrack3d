# Step 5: evaluation

Part of the [pipeline](../README.md), which explains how to run the scripts.

## `main_evaluate2d.py`

Runs the enabled detectors on the detection source (`configs/shared/detection_source.json`) and scores them against the ground-truth labels. The models are the `models` of `configs/detection.json`.

- **Metrics:** AP@0.2 / 0.5 / 0.5:0.95, P/R/F1, and a side-by-side model comparison. AP is reported as "AP" when the ground truth has one class and as "mAP" (the mean over classes) when it has more.
- **Confidence:** the models infer at a low `confidence_threshold` (0.001) and save every box with its confidence (`class xc yc w h conf`), so AP covers the whole precision-recall curve. The operating point is applied afterwards: P/R/F1 at `evaluation.pr_conf_threshold` (0.25), the boxes drawn at `visualisation.conf_threshold` (null = the same 0.25), and steps 7 to 9 track with `tracking3d.conf_threshold` (0.25).
- **Charts:** `summary.png` next to each `summary.txt`: AP per IoU and by object size, P/R/F1, and (batch) AP per input.
- **MMDetection models:** `"type": "mmdet_sahi"` evaluates a DINO / RT-DETR / ... checkpoint with the same SAHI slicing and merging as the YOLO models, and the same reports. The ground truth stays in YOLO format; no COCO conversion is needed.
- **Control vs cladding (batch):** after the per-input table, `summary.txt` has a section that puts each input in a domain by name (cladding if it matches `evaluation.cladding_pattern`, default `ft<N>_c<NN>_` as in `ft3_c02_...`; control otherwise) and pools the AP of each group, the same way as the ALL row. Each input is also checked against each model's own training images (found from the Ultralytics run's `args.yaml` / checkpoint, or the mmdet config's `train_dataloader.ann_file`; `training_data` in a model config overrides it) by the recording timestamp and slice time range in the file names: the same recording at another time, or another recording of the same experiment day (by the trial label, e.g. `c02` or `ft3_11`, not the filename date, which is wrong), goes in a separate "same day" column, and frames of the same recording whose time overlaps are reported with a WARNING and left out of the groups. `evaluation.domain_split: false` turns it off. It is also in the run's `metrics.json` under `domain_split`.
- **Optional:** track plots and annotated videos.
- **Output folder:** results go to `output/run_<datetime>/`, or to `output/<name>/` with `--run-name <name>` (refused if that folder exists).
- **Cache:** predictions are cached and reused while the model and frames are unchanged. Only `run_*` folders are searched, so a `--run-name` folder's predictions are not reused by later runs.
- **Batch source:** with a batch source (`shared/detection_source.batch.example.json`), each camera video becomes one input of the run, and that run is what the 3D scripts (steps 7 to 9) work on.

## `main_benchmark_speed.py`

Re-times the inference speed of detectors that have already been evaluated. The FPS in an evaluation's `summary.txt` is measured over the whole test set, whatever else the machine was doing at the time; this measures it under controlled conditions, for a paper table.

- **Models:** each is `<evaluation run folder>:<model name>` (the `MODELS` setting defaults to the four DS1 models of Table 2). Its settings (weights, slicing, batch size, thresholds) come from the `prediction_params.json` that run saved, so they are exactly what produced its AP. `--device cuda:1` runs every model on another GPU instead; this changes speed only.
- **Frames:** the same `--frames` (200) test frames for every model, evenly spaced over all inputs of the first model's run, decoded into RAM first so disk reads and decoding are never timed.
- **Timing:** only `detector.predict()` (SAHI slicing, forward passes, merging), as in the evaluation runs, after `--warmup` (20) untimed frames. Models run one at a time and are unloaded in between (an mmdet worker is stopped). `--rounds` (2) repeats the set in reversed order, so drift in machine load shows as a spread between rounds rather than favouring one model.
- **Idle check:** before each model, other compute processes on that GPU are listed, its utilisation is sampled, and the CPU load average is recorded (SAHI's slicing and merging run on the CPU). Anything found is a WARNING in the output; `--strict` stops instead. A GPU driving a monitor reads 5-30% utilisation with nothing running, so the process list is the main check (`--util-limit`, default 50%).
- **Output:** `output/speed_benchmark_<datetime>/` (or `--run-name`; `--save-root` writes elsewhere): `summary.txt` (ms/frame mean, median, p5/p95, FPS, FPS per round, and the FPS of the original evaluation run for comparison), `benchmark.csv`, and `benchmark.json` with the per-frame times and the machine state before each model.
- **Time:** about 10 minutes for the default four models, 200 frames and 2 rounds; most of it is DINO (~1 s/frame).
