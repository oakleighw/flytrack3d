"""Control vs cladding split of a batch evaluation, checked against each model's training data.

Each batch input is put in a domain by its name: cladding if it matches evaluation.cladding_pattern
(default "ft<N>_c<NN>_", e.g. ft3_c02_...), control otherwise. It is then compared with the training
images of each model, by the recording the file names come from:

    "<trial>_<YYMMDD>-<HHMMSS>_<camera>_session<k>..._sliced_HH_MM_SS_HH_MM_SS..."

    seen      the training data has frames of the same recording (any camera) whose time range
              overlaps the input's, or the same recording where either time range is unknown
              (flagged as "possible"). Reported with a WARNING and left out of the group AP.
    same_day  the training data has the same recording at a different time, or another clip of the
              same experiment day. Still unseen frames, but reported in a column of its own.
    unseen    neither.
    unknown   the model's training data could not be found (training_data in the model config
              sets it: a data.yaml, train.txt, image folder or COCO json).

The experiment day is the trial label in the name (ft3_c02_... = cladding day 2, ft3_11_... = control
day 11), NOT the date: the cameras' dates and times are wrong. The timestamp is only used as an
identifier of the recording. Clips with no day label (ft3_training1, ft2 datasets) share no day.

The groups are pooled the way the batch's ALL row is: one precision-recall curve over the frames of
every input in the group, not an average of per-input AP. Besides the domain x status groups there
are pooled groups of every input of a domain ("Control (all)", "Cladding (all)") and of every input
of an experiment day ("C02", "Day 8", ...; day_labels), each with its status per model; SEEN inputs
are left out of these too.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CLADDING_PATTERN = r"(?:^|_)ft\d+_c\d+_"

_STAMP = re.compile(r"(?<!\d)(\d{6})-(\d{4,6})(?!\d)")                  # 260720-133313 (ft2 names: 250821-0756)
# ft3_c02_260628-..., ft3_11_260627-..., ft3_1_snippet_...; the lookahead skips ft2_3_fulldataset_ and ft3_training1_
_DAY = re.compile(r"(?:^|_)(ft\d+)_(c?)0*(\d+)_(?=\d{6}-\d{4}|snippet)")
_RANGE = re.compile(r"(?:sliced|snip)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)")  # sliced_00_29_30_00_29_56
_CAMERA = re.compile(r"^_(.+?)_session")
_FRAME_SUFFIX = re.compile(r"_(?:frame_\d+|empty_b\d+).*$")
_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class Source:
    """Where a clip (or a training tile) was cut from."""
    day: str | None                            # experiment day from the trial label, e.g. ft3_c2, ft3_11
    recording: str | None                      # YYMMDD-HHMMSS, only an identifier (the clock is wrong)
    camera: str | None
    start_s: int | None                        # slice range within the recording, seconds
    end_s: int | None

    def range_text(self) -> str:
        if self.start_s is None:
            return "time range unknown"
        hms = lambda s: f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
        return f"{hms(self.start_s)}-{hms(self.end_s)}"


def parse_source(name: str) -> Source | None:
    m, d = _STAMP.search(name), _DAY.search(name)
    day = f"{d.group(1)}_{d.group(2)}{d.group(3)}" if d else None
    if not m:                                  # e.g. ft3_1_snippet_33m29s_bottom: a day but no recording
        return Source(day, None, None, None, None) if day else None
    cam = _CAMERA.match(name[m.end():])
    r = _RANGE.search(name, m.end())
    start = end = None
    if r:
        h1, m1, s1, h2, m2, s2 = map(int, r.groups())
        start, end = h1 * 3600 + m1 * 60 + s1, h2 * 3600 + m2 * 60 + s2
    return Source(day=day, recording=f"{m.group(1)}-{m.group(2)}", camera=cam.group(1) if cam else None,
                  start_s=start, end_s=end)


def domain_of(name: str, pattern: str = DEFAULT_CLADDING_PATTERN) -> str:
    return "cladding" if re.search(pattern, name) else "control"


def day_labels(names: list[str]) -> dict[str, str | None]:
    """{input: day group label}: the trial label after the ftN_ prefix (ft3_c02_ -> "C02",
    ft3_8_ -> "Day 8"), never the filename date. The series is prefixed ("ft2 C02") only when the
    inputs come from more than one ftN series. None = no day label (left out of the day groups)."""
    found = {n: _DAY.search(n) for n in names}
    series = {m.group(1) for m in found.values() if m}
    out = {}
    for n, m in found.items():
        if not m:
            out[n] = None
            continue
        label = f"C{int(m.group(3)):02d}" if m.group(2) else f"Day {int(m.group(3))}"
        out[n] = f"{m.group(1)} {label}" if len(series) > 1 else label
    return out


def day_order(label: str) -> tuple:
    """Sort key for day labels: control days (Day N) first, then cladding days (CNN), by number."""
    m = re.fullmatch(r"(?:(ft\d+) )?(?:Day (\d+)|C(\d+))", label)
    return (m.group(1) or "", 0, int(m.group(2))) if m.group(2) else (m.group(1) or "", 1, int(m.group(3)))


# ----------------------------------------------------------------------------- training data

def _read_yaml(path: Path) -> dict:
    import yaml
    return yaml.safe_load(path.read_text()) or {}


def _images_from_entry(entry: Path) -> list[str]:
    """A YOLO train entry: a .txt list of images, an image folder, or a single image."""
    if entry.suffix == ".txt" and entry.is_file():
        return [Path(line.strip()).name for line in entry.read_text().splitlines() if line.strip()]
    if entry.is_dir():
        return [p.name for p in entry.rglob("*") if p.suffix.lower() in _IMAGE_EXT]
    if entry.suffix.lower() in _IMAGE_EXT:
        return [entry.name]
    raise FileNotFoundError(entry)


def _images_from_data_yaml(path: Path) -> list[str]:
    data = _read_yaml(path)
    root = Path(data["path"]) if data.get("path") else path.parent
    if not root.is_absolute():
        root = path.parent / root
    entries = data["train"] if isinstance(data["train"], list) else [data["train"]]
    return [n for e in entries for n in _images_from_entry(Path(e) if Path(e).is_absolute() else root / e)]


def _images_from_coco(path: Path) -> list[str]:
    return [Path(im["file_name"]).name for im in json.loads(path.read_text())["images"]]


def _images_from(path: Path) -> list[str]:
    if path.suffix == ".json":
        return _images_from_coco(path)
    if path.suffix in (".yaml", ".yml"):
        return _images_from_data_yaml(path)
    return _images_from_entry(path)


def _ultralytics_data_yaml(model_path: Path) -> Path | None:
    args = model_path.parent.parent / "args.yaml"         # <run>/weights/best.pt -> <run>/args.yaml
    if args.is_file() and _read_yaml(args).get("data"):
        return Path(_read_yaml(args)["data"])
    import torch                                         # the checkpoint keeps its training args too
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    data = (ckpt.get("train_args") or {}).get("data")
    return Path(data) if data else None


def _mmdet_train_ann(config_path: Path) -> Path | None:
    text = config_path.read_text()
    i = text.find("train_dataloader = dict(")
    if i < 0:
        return None
    block = text[i:]
    ann = re.search(r"ann_file=\s*'([^']+)'", block)
    if not ann:
        return None
    ann_path = Path(ann.group(1))
    if not ann_path.is_absolute():
        root = re.search(r"data_root=\s*'([^']+)'", block)
        ann_path = Path(root.group(1) if root else ".") / ann_path
    return ann_path


def training_data_path(model_cfg: dict) -> Path | None:
    """The training set behind a model: model_cfg["training_data"] if set, else found from the
    Ultralytics run's args.yaml / checkpoint or the mmdet config's train_dataloader."""
    if model_cfg.get("training_data"):
        return Path(model_cfg["training_data"])
    model_path = Path(model_cfg["model_path"]) if model_cfg.get("model_path") else None
    if model_cfg.get("config_path"):                      # mmdet
        return _mmdet_train_ann(Path(model_cfg["config_path"]))
    if model_path and model_path.suffix == ".pt" and model_path.is_file():
        return _ultralytics_data_yaml(model_path)
    return None


_SOURCES_CACHE: dict[str, dict[str, list[Source]]] = {}


def training_sources(path: Path) -> dict[str | None, list[Source]]:
    """{recording: [Source per training clip]} of the images in a training set (cached).
    Clips with a day but no recording timestamp are under None."""
    key = str(path)
    if key not in _SOURCES_CACHE:
        clips = {_FRAME_SUFFIX.sub("", Path(n).stem) for n in _images_from(path)}
        by_rec: dict[str | None, set[Source]] = {}
        for c in clips:
            s = parse_source(c)
            if s:
                by_rec.setdefault(s.recording, set()).add(s)
        _SOURCES_CACHE[key] = {r: sorted(v, key=lambda s: (s.camera or "", s.start_s or -1))
                               for r, v in by_rec.items()}
    return _SOURCES_CACHE[key]


# ----------------------------------------------------------------------------- classification

def classify(name: str, sources: dict[str, list[Source]] | None) -> tuple[str, str]:
    """(status, detail) of one input against one model's training sources (None = unknown)."""
    if sources is None:
        return "unknown", "training data not found"
    src = parse_source(name)
    if src is None:
        return "unseen", "no recording timestamp or day label in the name, not checked"
    same_rec = sources.get(src.recording, []) if src.recording else []
    for t in same_rec:
        if src.start_s is None or t.start_s is None:
            return "seen", f"possible: same recording ({t.camera}, {t.range_text()}), time range unknown"
        if src.start_s < t.end_s and t.start_s < src.end_s:
            return "seen", f"same recording, overlapping time ({t.camera}, {t.range_text()})"
    if same_rec:
        return "same_day", "same recording, other time: " + ", ".join(
            f"{t.camera} {t.range_text()}" for t in same_rec)
    day = sorted({t.recording or "no timestamp" for ts in sources.values() for t in ts
                  if src.day and t.day == src.day})
    if day:
        return "same_day", f"same day ({src.day}), other recording(s): " + ", ".join(day)
    return "unseen", ""


GROUPS = [("control", "unseen"), ("control", "same_day"), ("cladding", "unseen"), ("cladding", "same_day"),
          ("control", "seen"), ("cladding", "seen")]
GROUP_LABEL = {("control", "unseen"): "Control", ("control", "same_day"): "Control (same day)",
               ("cladding", "unseen"): "Cladding", ("cladding", "same_day"): "Cladding (same day)",
               ("control", "seen"): "Control SEEN", ("cladding", "seen"): "Cladding SEEN"}
# Pooled groups added after the ones above: every input of a domain, whatever its status (SEEN
# inputs still left out), then one group per experiment day (day_labels).
DOMAIN_ALL_LABEL = {"control": "Control (all)", "cladding": "Cladding (all)"}


def status_text(statuses: list[str], n_seen: int) -> str:
    """Status of a pooled group for one model, from its members' statuses ("unknown" counts as unseen,
    as in group_of): "unseen", "same_day", "unseen+same_day", plus how many SEEN inputs were left out."""
    kept = sorted({"unseen" if s == "unknown" else s for s in statuses if s != "seen"}, reverse=True)
    text = "+".join(kept) if kept else "all SEEN"
    return f"{text}, {n_seen} SEEN out" if n_seen and kept else text


def split_inputs(input_names: list[str], models: dict[str, dict], pattern: str) -> dict:
    """{"inputs": {input: {"domain", "status": {model: (status, detail)}}},
        "training_data": {model: path or None}, "errors": {model: message}}.
    Status "unknown" counts as unseen when grouping (the report says so)."""
    out = {"inputs": {n: {"domain": domain_of(n, pattern), "status": {}} for n in input_names},
           "training_data": {}, "errors": {}}
    for model, cfg in models.items():
        sources = None
        try:
            path = training_data_path(cfg)
            out["training_data"][model] = str(path) if path else None
            if path:
                sources = training_sources(path)
        except Exception as e:  # a missing training set must not sink the evaluation
            out["errors"][model] = f"{type(e).__name__}: {e}"
        for n in input_names:
            out["inputs"][n]["status"][model] = classify(n, sources)
    return out


def group_of(split: dict, input_name: str, model: str) -> tuple[str, str]:
    item = split["inputs"][input_name]
    status = item["status"][model][0]
    return item["domain"], "unseen" if status == "unknown" else status
