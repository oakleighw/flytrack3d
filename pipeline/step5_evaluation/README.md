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

## `main_plot_overall.py` and `main_plot_generalisation.py`

Draw the result figures from the metrics that `main_evaluate2d.py` saved in its run folders; nothing is re-run. Config: `configs/figures.json` (every run in `output/`), or `--config configs/figures.paper8.json` for the paper's figures.

- **Overall** (`main_plot_overall.py`): one panel each for AP50, AP50:95 and best F1 (IoU 0.5, at each model's own best-F1 confidence) on the whole pooled test set, each panel with its own y range. x = DS1, DS1 with mosaic 0.25 (the DS2 settings), DS2, DS2-P (pruned). A model with no run at a stage is bridged by a dashed line (RT-DETRv2 had no settings to change); a model with one run is one marker (DINO).
- **Generalisation** (`main_plot_generalisation.py`): AP50 for Control, C04 (cladding, same session), C02 and C03 (cladding, new days), all on one y range. x = DS1, DS2, DS2-P; for the YOLO models DS1 is their mosaic 0.25 run (`ds1_source` in the config). Each value is one COCO evaluation pooled over every frame of the condition's videos (the run's `domain_split` group in `metrics.json`), not an average of per-video scores; the loader checks each group holds all its videos' frames.
- **Runs:** with a `runs` list (as in `figures.paper8.json`), each entry names its run folder, model and stage, and is checked against the run's own files: the architecture (YOLO checkpoint's model yaml, mmdet config's model type and backbone depth), the training dataset, the YOLO mosaic settings and the 640 px input. Any disagreement, or two runs of one model and stage, stops the script. With no list, every folder under `output/` with a `metrics.json` is mapped that way: runs that cannot be mapped (old metrics format, other input or slice sizes, P2 head, unknown dataset) are skipped with a WARNING, several runs of one model and stage are plotted separately (open markers, labelled by test set or folder) with a WARNING, and so is a figure whose runs were scored on different test sets. `output/evaluation_figures/` and `output/training/` are never read as runs.
- **Check:** `paper_check` in the config holds reference values (the paper's Tables 2-4 and 6); the loaded values are compared at 3 d.p. and every mismatch is printed. They are never plotted.
- **Style:** one colour and marker per model in both figures (colourblind-safe, separate in greyscale), shifted sideways by the same amount in every panel; one shared legend; panels labelled (a), (b), ... and no overall title. Width, height, font size (7 pt minimum) and dpi are config settings; the scripts print a LAYOUT PROBLEM for any smaller text, text off the figure or overlapping text.
- **Output:** `output/evaluation_figures/<name>.pdf`, `<name>.png` (300 dpi) and `<name>.csv` (every plotted value with its run folder, model key, the stage it is plotted at and the run's own stage), names from the config. Rerunning overwrites them.

## `main_score_published_rules.py`

Re-scores the saved predictions of the config's `runs` with the match rules of three published small-insect studies, for the paper's comparison with related work (config: `configs/figures.paper8.json`). Nothing is re-run. The logic is in `detection/published_rules.py`.

- **Rules:** Roosjen et al.: PR-AUC, where a detection is correct if its centre is within 50 px of a true centre. There is also a size-scaled version, with the limit at 0.66 x sqrt(w x h) of the true box, because their 50 px was about 0.66 of their ~75 px flies. Bjerge et al.: best F1, with its precision, recall and confidence, at IoU > 0.25. Onal and Chen: AP50 on COCO-small flies, from the existing evaluator (`evaluate_detections`, area range `small`).
- **Matching:** the same as the evaluator. Per frame, the top 100 detections go in confidence order, and each takes the best still-unmatched true box that passes the rule (highest IoU, or nearest centre). Extra detections are false positives. AP and best F1 use the evaluator's own functions; PR-AUC is the same 101-point interpolated area as AP.
- **Groups:** the full test set, Control, C04, C02 and C03, each pooled over all its frames as in `main_plot_generalisation.py`.
- **Check:** before scoring, the same matcher at IoU >= 0.5 must reproduce each run's saved best F1, P, R, confidence and AP50 (`paper_rows.csv`, 3 d.p.). If any differs, the script stops and writes nothing.
- **Output:** `output/evaluation_figures/<names.published_rules>.csv` (`published_rules_paper8.csv`), with one row per run and group, and the full-test table printed. Rerunning overwrites it.

## `main_plot_visibility.py`

The paper's figure of how hard the flies are to see (config: `configs/figures.visibility.json`). It shows ground-truth boxes, not predictions.

- **Layout:** 2 x 4 small panels, one per condition (Close, Far, Motion blur, Dark, Cladding, Soil, Near lure, Low contrast). Each is a `crop_px` (96) px crop centred on the box centre, all at one scale so the fly sizes compare directly. On the right is one square panel as tall as both rows, zoomed on one fly (`zoom`, 24 px), with the box's width and height drawn as dimension lines. Each small panel is titled with its condition and the box's `w x h px`. One `scale_bar_px` (20 px) scale bar sits on the first panel. There are no boxes or borders.
- **Pixels:** shown unchanged, with no change of brightness, contrast or sharpness. They are enlarged only by repeating pixels (nearest neighbour). Test frames are full frames. A train or val tile with a `full_frame` (`{video, frame}` under `${raw_recordings}`) is cropped from that raw frame, after a check that the tile is an exact crop of it. Other tiles are 640 x 640 crops of the original frames (not resized), used as they are.
- **Versions:** `outputs` in the config. `fly_visibility` has the condition and box size above each panel. `fly_visibility_letters` has only (a) to (i), for the caption to name; its CSV gives each letter's condition and box size.
- **Output:** `output/evaluation_figures/<name>.pdf`, `.png` (300 dpi) and `.csv` for each version (each panel's letter, split, video, frame, label line, image, box in pixels, crop corner and where its pixels come from). Width, font size and dpi are config settings, and the script prints a LAYOUT PROBLEM for text under 7 pt or overlapping text.

## `main_benchmark_speed.py`

Re-times the inference speed of detectors that have already been evaluated. The FPS in an evaluation's `summary.txt` is measured over the whole test set, whatever else the machine was doing at the time; this measures it under controlled conditions, for a paper table.

- **Models:** each is `<evaluation run folder>:<model name>` (the `MODELS` setting defaults to the four DS1 models of Table 2). Its settings (weights, slicing, batch size, thresholds) come from the `prediction_params.json` that run saved, so they are exactly what produced its AP. `--device cuda:1` runs every model on another GPU instead; this changes speed only.
- **Frames:** the same `--frames` (200) test frames for every model, evenly spaced over all inputs of the first model's run, decoded into RAM first so disk reads and decoding are never timed.
- **Timing:** only `detector.predict()` (SAHI slicing, forward passes, merging), as in the evaluation runs, after `--warmup` (20) untimed frames. Models run one at a time and are unloaded in between (an mmdet worker is stopped). `--rounds` (2) repeats the set in reversed order, so drift in machine load shows as a spread between rounds rather than favouring one model.
- **Idle check:** before each model, other compute processes on that GPU are listed, its utilisation is sampled, and the CPU load average is recorded (SAHI's slicing and merging run on the CPU). Anything found is a WARNING in the output; `--strict` stops instead. A GPU driving a monitor reads 5-30% utilisation with nothing running, so the process list is the main check (`--util-limit`, default 50%).
- **Output:** `output/speed_benchmark_<datetime>/` (or `--run-name`; `--save-root` writes elsewhere): `summary.txt` (ms/frame mean, median, p5/p95, FPS, FPS per round, and the FPS of the original evaluation run for comparison), `benchmark.csv`, and `benchmark.json` with the per-frame times and the machine state before each model.
- **Time:** about 10 minutes for the default four models, 200 frames and 2 rounds; most of it is DINO (~1 s/frame).
