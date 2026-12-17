"""Evaluation runs for the step-5 result figures: find them, map each to a model and training stage,
and read the metrics the figures plot. Nothing here writes to a run folder.

    figure_settings  the figures section of a loaded config, its output_dir and save_dir
    load_runs        the runs of a figures config: its "runs" list, or (none) every evaluation folder
    check_test_sets  warn when the runs of one figure were scored on different test sets
    check_against    compare plotted values with reference values (only a check, never plotted)
    series           group runs into the lines of a figure
    write_csv        the plotted values of one figure, with the folder each came from

Where the values come from (metrics.json of a main_evaluate2d.py batch run):

    AP50 / AP50:95   pooled.<model>.average_precision["AP@0.5" / "AP@0.5:0.95"].all
    best F1          pooled.<model>.precision_recall["IoU@0.5"].best_f1.f1  (at the model's own best conf)
    per condition    domain_split.groups.<model>[<group>].average_precision["AP@0.5"].all: one COCO
                     evaluation pooled over every frame of the group's videos, not an average of videos

How a run is mapped (and, with a run list, cross-checked against the config):

    model    YOLO: the checkpoint's own model yaml (yolo11s.yaml / yolov12s.yaml; its args.yaml can
             name a last.pt when the run was resumed). MMDetection: the top-level model type and
             backbone depth of the merged config (RTDETR + ResNet-18 / DINO + ResNet-50).
    stage    the training dataset's folder name (config "datasets"), and for YOLO the mosaic and
             close_mosaic it trained with (config "yolo_augmentation"): DS1 with the default mosaic
             is "DS1", DS1 with the DS2 settings is "DS1 (DS2 settings)".
    input    the training image size and the evaluation slice size must be config "input_size".
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from detection.test_domains import training_data_path

MODELS = ("YOLO11s", "YOLO12s", "RT-DETRv2", "DINO")   # fixed order: legend, colours, sideways shift
STAGES = ("DS1", "DS1 (DS2 settings)", "DS2 unpruned", "DS2 pruned")
YOLO_YAMLS = {"yolo11s.yaml": "YOLO11s", "yolov12s.yaml": "YOLO12s", "yolo12s.yaml": "YOLO12s"}
MMDET_ARCHS = {("RTDETR", 18): "RT-DETRv2", ("DINO", 50): "DINO"}
SEARCH_DEPTH = 2          # run folders are looked for this many levels under output_dir (e.g. _legacy_backup/<run>)
NOT_RUNS = ("training",)  # folders under output_dir that hold training runs, not evaluations


class Unmappable(Exception):
    """A run that cannot be put on a model and training stage; the message says why."""


@dataclass
class Run:
    folder: str                 # run folder, relative to output_dir (a run list names it as "run")
    model_key: str              # the model's name inside the run (metrics.json "pooled" key)
    model: str                  # one of MODELS
    stage: str                  # one of STAGES
    scores: dict                # "AP50", "AP50:95", "F1" on the pooled test set
    groups: dict                # group label -> AP50 pooled over that group's frames
    group_frames: dict          # group label -> frames in the group's evaluation
    group_problems: list        # groups whose frame count is not the sum of their videos' frames
    test_set: tuple             # sorted input (video) names
    frames: int                 # frames of the pooled test set
    label: str = ""             # legend label of the line it is drawn on (set by series)
    provenance: dict = field(default_factory=dict)


def warn(msg: str) -> None:
    print(f"WARNING: {msg}")


# ----------------------------------------------------------------------------- reading a run
def _read_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _model_configs(run_dir: Path) -> dict[str, dict]:
    """{model name: its model config} as the run saved it (metadata.json, else config.json)."""
    out = {}
    if (run_dir / "metadata.json").is_file():
        for name, m in (_read_json(run_dir / "metadata.json").get("models") or {}).items():
            if isinstance(m, dict) and m.get("model_config"):
                out[name] = m["model_config"]
    if (run_dir / "config.json").is_file():
        for m in _read_json(run_dir / "config.json").get("models") or []:
            out.setdefault(m.get("name"), m)
    return out


@lru_cache(maxsize=None)
def _yolo_checkpoint(path: str) -> tuple[str, dict]:
    """(model yaml file, train_args) saved inside an Ultralytics checkpoint."""
    import torch   # only when a YOLO run is mapped
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = ckpt.get("ema") or ckpt.get("model")
    yaml_file = (getattr(net, "yaml", None) or {}).get("yaml_file", "")
    return Path(str(yaml_file)).name, dict(ckpt.get("train_args") or {})


@lru_cache(maxsize=None)
def _mmdet_arch(config_path: str) -> tuple[str, int | None]:
    """(top-level model type, first backbone depth) of a merged MMDetection config."""
    text = Path(config_path).read_text()
    block = re.search(r"^model = dict\((.*?)\n(?=\S)", text, re.S | re.M)   # up to the next top-level line
    if not block:
        raise Unmappable(f"no 'model = dict(' block in {config_path}")
    types = re.findall(r"^    type='(\w+)'", block.group(1), re.M)
    depth = re.search(r"depth=(\d+)", block.group(1))
    if len(types) != 1:
        raise Unmappable(f"cannot read the model type of {config_path} (found {types})")
    return types[0], int(depth.group(1)) if depth else None


def _dataset_name(path: str | Path) -> str:
    """The dataset folder of a data.yaml or COCO annotations file, without a '_coco' suffix."""
    p = Path(path)
    if p.parent.name == "annotations":
        p = p.parent.parent
    elif p.suffix in (".yaml", ".yml", ".json", ".txt"):
        p = p.parent
    return re.sub(r"_coco$", "", p.name)


def _dataset_stage(path, datasets: dict) -> str:
    name = _dataset_name(path)
    found = [stage for stage, names in datasets.items() if name in names]
    if len(found) != 1:
        raise Unmappable(f"training data '{name}' is not one of the config's datasets" if not found
                         else f"training data '{name}' is listed under several datasets: {found}")
    return found[0]


def _augmentation(args: dict, settings: dict) -> str | None:
    """Which named YOLO augmentation set (config "yolo_augmentation") a run trained with."""
    for name, want in settings.items():
        if all(args.get(k) == v for k, v in want.items()):
            return name
    return None


def describe(run_dir: Path, model_key: str, metrics: dict, settings: dict) -> dict:
    """{"model", "stage", ...evidence} for one model of one run, from what the run saved.
    Raises Unmappable with the reason when it cannot be worked out."""
    cfg = _model_configs(run_dir).get(model_key)
    if not cfg:
        raise Unmappable("the run saved no model config (no config.json / metadata.json entry), "
                         "so its weights cannot be traced")
    size = settings["input_size"]
    slice_w = cfg.get("slice_width")
    if slice_w is not None and slice_w != size:
        raise Unmappable(f"evaluated with {slice_w} px slices, not {size}")
    if cfg.get("image_size") not in (None, size):
        raise Unmappable(f"evaluated at image_size {cfg.get('image_size')}, not {size}")
    model_path = cfg.get("model_path", "")
    ev = {"weights": model_path}

    if cfg.get("type") == "mmdet_sahi" or cfg.get("config_path"):
        if not cfg.get("config_path") or not Path(cfg["config_path"]).is_file():
            raise Unmappable(f"its mmdet config is missing: {cfg.get('config_path')}")
        arch = _mmdet_arch(cfg["config_path"])
        model = MMDET_ARCHS.get(arch)
        if not model:
            raise Unmappable(f"model {arch[0]} with depth-{arch[1]} backbone is not one of {MODELS}")
        saved = ((metrics.get("domain_split") or {}).get("split") or {}).get("training_data", {}).get(model_key)
        data = saved or training_data_path(cfg)
        if not data:
            raise Unmappable("its training data cannot be found")
        stage = _dataset_stage(data, settings["datasets"])
        ev.update(arch=f"{arch[0]} depth {arch[1]}", data=_dataset_name(data))
    else:
        if not model_path.endswith(".pt") or not Path(model_path).is_file():
            raise Unmappable(f"its weights are missing: {model_path}")
        yaml_file, args = _yolo_checkpoint(model_path)
        model = YOLO_YAMLS.get(yaml_file)
        if not model:
            raise Unmappable(f"model yaml '{yaml_file}' is not one of {MODELS} (a variant)")
        if args.get("imgsz") != size:
            raise Unmappable(f"trained at imgsz {args.get('imgsz')}, not {size}")
        stage = _dataset_stage(args.get("data", ""), settings["datasets"])
        aug = _augmentation(args, settings["yolo_augmentation"])
        mos = f"mosaic {args.get('mosaic')}, close_mosaic {args.get('close_mosaic')}"
        if stage == "DS1" and aug == "ds2":
            stage = "DS1 (DS2 settings)"
        elif not (stage == "DS1" and aug == "default") and aug != "ds2":
            raise Unmappable(f"trained on {stage} with {mos}, which is not a stage of the figures")
        ev.update(arch=yaml_file, data=_dataset_name(args.get("data", "")), augmentation=mos)
    return {"model": model, "stage": stage, **ev}


def _group_members(metrics: dict, label: str) -> list[str]:
    """The inputs whose frames a domain_split group should hold."""
    ds = metrics["domain_split"]
    if label in ("Control (all)", "Cladding (all)"):
        dom = label.split()[0].lower()
        return [n for n, v in ds["split"]["inputs"].items() if v.get("domain") == dom]
    return [n for n, d in (ds.get("days") or {}).items() if d == label]


def read_run(run_dir: Path, folder: str, model_key: str, model: str, stage: str, groups: list[str]) -> Run:
    """The metrics of one model of one run, and the pooled AP50 of each named group (if it has it)."""
    metrics = _read_json(run_dir / "metrics.json")
    p = metrics["pooled"][model_key]
    g_all = ((metrics.get("domain_split") or {}).get("groups") or {}).get(model_key, {})
    g_ap, g_frames, problems = {}, {}, []
    for label in groups:
        if label not in g_all:
            continue
        g_ap[label] = g_all[label]["average_precision"]["AP@0.5"]["all"]
        g_frames[label] = g_all[label]["settings"]["images"]
        expected = sum(metrics["inputs"][n][model_key]["settings"]["images"]
                       for n in _group_members(metrics, label) if model_key in metrics["inputs"].get(n, {}))
        if expected != g_frames[label]:
            problems.append(f"{label}: {g_frames[label]} frames evaluated, its videos have {expected}")
    return Run(folder=folder, model_key=model_key, model=model, stage=stage,
               scores={"AP50": p["average_precision"]["AP@0.5"]["all"],
                       "AP50:95": p["average_precision"]["AP@0.5:0.95"]["all"],
                       "F1": p["precision_recall"]["IoU@0.5"]["best_f1"]["f1"]},
               groups=g_ap, group_frames=g_frames, group_problems=problems,
               test_set=tuple(sorted(metrics.get("inputs", {}))), frames=p["settings"]["images"], label=model)


# ----------------------------------------------------------------------------- finding runs
def _pooled_keys(metrics: dict) -> list[str]:
    pooled = metrics.get("pooled") or {}
    old = [k for k, v in pooled.items() if "average_precision" not in v]
    if old:
        raise Unmappable("old metrics.json format (no 'average_precision')")
    return list(pooled)


def _listed(settings: dict, output_dir: Path, groups: list[str]) -> list[Run]:
    runs, errors = [], []
    for entry in settings["runs"]:
        folder, model, stage = entry.get("run"), entry.get("model"), entry.get("stage")
        where = f"runs entry {folder!r}"
        if model not in MODELS or stage not in STAGES:
            errors.append(f"{where}: model must be one of {MODELS} and stage one of {STAGES} "
                          f"(got {model!r}, {stage!r})")
            continue
        run_dir = output_dir / folder
        if not (run_dir / "metrics.json").is_file():
            errors.append(f"{where}: no metrics.json in {run_dir}")
            continue
        metrics = _read_json(run_dir / "metrics.json")
        try:
            keys = _pooled_keys(metrics)
        except Unmappable as e:
            errors.append(f"{where}: {e}")
            continue
        key = entry.get("model_key") or (keys[0] if len(keys) == 1 else None)
        if key not in keys:
            errors.append(f"{where}: holds models {keys}; set 'model_key' to one of them")
            continue
        run = read_run(run_dir, folder, key, model, stage, groups)
        try:
            run.provenance = describe(run_dir, key, metrics, settings)
            got = (run.provenance["model"], run.provenance["stage"])
            if got != (model, stage):
                errors.append(f"{where}: the config says {model} / {stage}, but the run's own files say "
                              f"{got[0]} / {got[1]} ({run.provenance})")
        except Unmappable as e:
            warn(f"{where}: cannot confirm it is {model} / {stage} from its own files: {e}")
        if run.group_problems:
            errors.append(f"{where}: group frame counts do not add up: {'; '.join(run.group_problems)}")
        runs.append(run)
    seen: dict[tuple, list[str]] = {}
    for r in runs:
        seen.setdefault((r.model, r.stage), []).append(f"{r.folder}:{r.model_key}")
    errors += [f"{m} / {s} is matched by more than one run: {', '.join(f)}" for (m, s), f in seen.items() if len(f) > 1]
    if errors:
        raise SystemExit("The figures config's run list has problems; nothing was plotted:\n  "
                         + "\n  ".join(errors))
    return runs


def _all(output_dir: Path, save_dir: Path, settings: dict, groups: list[str]) -> list[Run]:
    found = sorted(p.parent for p in output_dir.glob("/".join(["*"] * SEARCH_DEPTH) + "/metrics.json")) \
        + sorted(p.parent for p in output_dir.glob("*/metrics.json"))
    runs = []
    for run_dir in sorted(set(found)):
        folder = run_dir.relative_to(output_dir).as_posix()
        if run_dir.resolve() == save_dir.resolve() or save_dir.resolve() in run_dir.resolve().parents \
                or folder.split("/")[0] in NOT_RUNS:
            continue
        metrics = _read_json(run_dir / "metrics.json")
        try:
            keys = _pooled_keys(metrics)
        except Unmappable as e:
            warn(f"skipped {folder}: {e}")
            continue
        for key in keys:
            try:
                prov = describe(run_dir, key, metrics, settings)
            except Unmappable as e:
                warn(f"skipped {folder} ({key}): {e}")
                continue
            run = read_run(run_dir, folder, key, prov["model"], prov["stage"], groups)
            run.provenance = prov
            for problem in run.group_problems:
                warn(f"{folder} ({key}): group frame counts do not add up: {problem}")
            runs.append(run)
    by: dict[tuple, list[Run]] = {}
    for r in runs:
        by.setdefault((r.model, r.stage), []).append(r)
    for (model, stage), rs in by.items():
        if len(rs) > 1:
            warn(f"{model} / {stage} is matched by {len(rs)} runs, plotted separately: "
                 + ", ".join(f"{r.folder} ({r.model_key})" for r in rs))
    print(f"{len(runs)} runs mapped from {output_dir}")
    return runs


def load_runs(settings: dict, output_dir: Path, save_dir: Path, groups: list[str] = ()) -> list[Run]:
    """The runs of a figures config: its "runs" list (each checked against the run's own files, and
    stopping on any problem), or with no list every evaluation folder under output_dir (unmappable
    ones skipped with a warning, duplicates kept and labelled by folder)."""
    if settings.get("runs"):
        return _listed(settings, output_dir, list(groups))
    return _all(output_dir, save_dir, settings, list(groups))


def figure_settings(config: dict) -> tuple[dict, Path, Path]:
    """(the "evaluation_figures" section, output_dir, save_dir); save_dir null = <output_dir>/evaluation_figures."""
    s = config.get("evaluation_figures")
    if not s:
        raise SystemExit("The config has no 'evaluation_figures' section (see configs/figures.example.json).")
    output_dir = Path(config["output_dir"])
    return s, output_dir, Path(s["save_dir"]) if s.get("save_dir") else output_dir / "evaluation_figures"


@dataclass
class Series:
    label: str          # legend label
    model: str
    duplicate: int      # 0 = the model's main line; 1, 2, ... = its other lines (open markers, other dashes)
    runs: list          # at most one run per stage


def series(runs: list[Run]) -> list[Series]:
    """The lines of a figure: one per model and test set, the largest test set first (the model's main
    line). A stage matched by several runs of the same model and test set keeps the first folder (by
    name) on the line; each other one is drawn on its own, labelled by its folder."""
    by: dict[tuple, list[Run]] = {}
    for r in sorted(runs, key=lambda r: (MODELS.index(r.model), -len(r.test_set), r.test_set, r.folder)):
        by.setdefault((r.model, r.test_set), []).append(r)
    test_sets = Counter(model for model, _ in by)
    out, n = [], Counter()
    for (model, ts), rs in by.items():
        main, extra = {}, []
        for r in rs:
            (extra.append(r) if r.stage in main else main.__setitem__(r.stage, r))
        label = model if test_sets[model] == 1 else f"{model}, {len(ts)} videos"
        out.append(Series(label, model, n[model], [main[s] for s in STAGES if s in main]))
        n[model] += 1
        for r in extra:
            out.append(Series(f"{model} ({r.folder})", model, n[model], [r]))
            n[model] += 1
    for s in out:
        for r in s.runs:
            r.label = s.label
    return out


# ----------------------------------------------------------------------------- checks and output
def check_test_sets(runs: list[Run], figure: str) -> None:
    sets: dict[tuple, list[str]] = {}
    for r in runs:
        sets.setdefault(r.test_set, []).append(r.folder)
    if len(sets) > 1:
        warn(f"{figure}: the runs were scored on {len(sets)} different test sets:\n" + "\n".join(
            f"    {len(ts)} videos: {', '.join(sorted(set(f)))}" for ts, f in sets.items()))


def check_against(values: list[dict], reference: list[dict] | None, keys: list[str], figure: str) -> int:
    """Compare plotted values (rounded to 3 d.p.) with reference rows {"model", "stage", key: value}.
    Prints every comparison that fails and returns the number of mismatches (missing counts as one)."""
    if not reference:
        return 0
    got = {(v["model"], v["stage"], v["metric"]): v["value"] for v in values}
    bad, n = [], 0
    for row in reference:
        for k in keys:
            if k not in row:
                continue
            n += 1
            v = got.get((row["model"], row["stage"], k))
            if v is None:
                bad.append(f"{row['model']} / {row['stage']} / {k}: not plotted (expected {row[k]:.3f})")
            elif round(v, 3) != round(row[k], 3):
                bad.append(f"{row['model']} / {row['stage']} / {k}: loaded {v:.5f} -> {v:.3f}, "
                           f"reference {row[k]:.3f}")
    print(f"\nCheck against the reference values ({figure}): {n - len(bad)} of {n} match at 3 d.p.")
    for b in bad:
        print(f"  MISMATCH {b}")
    return len(bad)


def write_csv(path: Path, values: list[dict]) -> None:
    """One row per plotted point: x_stage = where it is plotted, stage = the run's own training stage
    (they differ where e.g. a YOLO "DS1" point comes from its "DS1 (DS2 settings)" run)."""
    cols = ["figure", "panel", "metric", "model", "x_stage", "stage", "value", "folder", "model_key",
            "label", "test_videos", "frames"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for v in values:
            w.writerow({c: (f"{v[c]:.5f}" if c == "value" else v.get(c, "")) for c in cols})
