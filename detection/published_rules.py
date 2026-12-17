"""Saved predictions re-scored with the match rules of published small-insect studies (no inference).

  Roosjen et al.   PR-AUC, a detection is correct if its centre is within 50 px of a true centre
                   ("centre50"). Also a size-scaled version ("centre_scaled"): the limit is
                   0.66 x sqrt(w*h) of that true box (their 50 px was ~0.66 of their ~75 px flies;
                   50 px is ~3x our median fly).
  Bjerge et al.    best F1 (with P, R and its confidence) at IoU > 0.25 ("iou>0.25").
  Onal and Chen    AP at IoU 0.5 for COCO-small flies, from the existing evaluator
                   (detection.metrics.evaluate_detections, area range "small").

Matching for the first two is the evaluator's: per image, detections in confidence order (top 100),
each takes the best still-unmatched true box that passes the rule (highest IoU, or nearest centre);
unmatched detections are false positives. The curves use the evaluator's own _average_precision
(101-point interpolated area, the PR-AUC here) and _best_f1. The same matcher in "iou>=0.5" mode must
reproduce each run's saved best F1 at IoU 0.5 (paper_rows.csv) before anything is scored
(reproduction_check).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from common.datasets import discover_batch, load_dataset

from .metrics import _average_precision, _best_f1, box_iou, evaluate_detections
from .predictions import PRED_DIR, load_predictions
from .test_domains import DEFAULT_CLADDING_PATTERN, day_labels, domain_of

GROUPS = ["Full test", "Control", "C04", "C02", "C03"]
RULES = ("iou>=0.5", "iou>0.25", "centre50", "centre_scaled")
MAX_DETS = 100
CENTRE_PX = 50.0
SIZE_FACTOR = 0.66
TOLERANCE = 5e-4   # saved values are rounded to 3 d.p.


# ----------------------------------------------------------------------------- matching

def match_image(gt: np.ndarray, dt: np.ndarray, rule: str) -> tuple[np.ndarray, np.ndarray]:
    """One image. gt (N, 5) class + xyxy, dt (M, 6) xyxy + score + class (one class). Returns the
    score-sorted (scores, true-positive flags) of its top MAX_DETS detections."""
    if rule not in RULES:
        raise ValueError(f"Unknown rule {rule!r}; one of {RULES}")
    dt = dt[np.argsort(-dt[:, 4], kind="mergesort")][:MAX_DETS]
    g = gt[:, 1:5]
    tp = np.zeros(len(dt), bool)
    if len(dt) and len(g):
        if rule.startswith("iou"):
            q = box_iou(dt[:, :4], g)                       # higher is better
            ok = q >= 0.5 if rule == "iou>=0.5" else q > 0.25
        else:
            dc = (dt[:, :2] + dt[:, 2:4]) / 2
            gc = (g[:, :2] + g[:, 2:]) / 2
            d = np.linalg.norm(dc[:, None] - gc[None], axis=2)
            limit = (np.full(len(g), CENTRE_PX) if rule == "centre50"
                     else SIZE_FACTOR * np.sqrt((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])))
            ok = d <= limit[None]
            q = -d                                          # nearer is better
        taken = np.zeros(len(g), bool)
        for i in range(len(dt)):
            cand = np.where(ok[i] & ~taken, q[i], -np.inf)
            j = int(np.argmax(cand))
            if np.isfinite(cand[j]):
                taken[j] = True
                tp[i] = True
    return dt[:, 4], tp


def score(gts: dict, preds: dict, rule: str) -> dict:
    """Pooled over every frame of gts: AP (area under the PR curve) and the best-F1 operating point."""
    scores, tps, n_gt = [], [], 0
    for k, gt in gts.items():
        s, tp = match_image(gt, preds.get(k, np.zeros((0, 6))), rule)
        scores.append(s)
        tps.append(tp)
        n_gt += len(gt)
    scores, tp = np.concatenate(scores), np.concatenate(tps)
    order = np.argsort(-scores, kind="mergesort")
    scores, tp = scores[order], tp[order]
    best = _best_f1(scores, tp, ~tp, n_gt)
    return {"AP": _average_precision(tp, ~tp, n_gt), "F1": best["f1"], "P": best["precision"],
            "R": best["recall"], "conf": best["conf"], "n_gt": n_gt}


# ----------------------------------------------------------------------------- data

def load_run(run_dir: Path) -> tuple[dict, dict]:
    """({input name: (gts, preds)} from a run's saved predictions, its paper_rows.csv row)."""
    cfg = json.loads((run_dir / "config.json").read_text())
    model = next(iter(json.loads((run_dir / "metadata.json").read_text())["models"]))
    pairs, _ = discover_batch(cfg["dataset"])
    items = {}
    for pair in pairs:
        ds = load_dataset(pair)
        pred_dir = run_dir / pair["name"] / model / PRED_DIR
        if not pred_dir.is_dir():
            raise SystemExit(f"{run_dir.name}: no saved predictions for {pair['name']} ({pred_dir}). Stopping.")
        items[pair["name"]] = ({f.key: f.gt for f in ds.frames}, load_predictions(pred_dir, ds))
    with open(run_dir / "paper_rows.csv", newline="") as fh:
        saved = next(r for r in csv.DictReader(fh) if r["model"] == model)
    return items, saved


def group_members(names: list[str], pattern: str = DEFAULT_CLADDING_PATTERN) -> dict[str, list[str]]:
    """GROUPS -> input names: the whole test set, the control domain, and each cladding day."""
    days = day_labels(names)
    out = {"Full test": list(names), "Control": [n for n in names if domain_of(n, pattern) == "control"]}
    for d in GROUPS[2:]:
        out[d] = [n for n in names if days[n] == d]
    return out


def _pool(items: dict, names: list[str]) -> tuple[dict, dict]:
    return ({k: v for n in names for k, v in items[n][0].items()},
            {k: v for n in names for k, v in items[n][1].items()})


# ----------------------------------------------------------------------------- scoring

def reproduction_check(items: dict, saved: dict) -> dict[str, tuple[float, float]]:
    """{metric: (recomputed, saved)} at IoU >= 0.5 on the full test set; the caller stops on a mismatch."""
    s = score(*_pool(items, list(items)), "iou>=0.5")
    return {"F1": (s["F1"], float(saved["BestF1@0.5 F1"])), "P": (s["P"], float(saved["BestF1@0.5 P"])),
            "R": (s["R"], float(saved["BestF1@0.5 R"])), "conf": (s["conf"], float(saved["BestF1@0.5 conf"])),
            "AP50": (s["AP"], float(saved["AP50"]))}


def score_run(items: dict, model: str, stage: str, run: str) -> list[dict]:
    """One CSV row per group of GROUPS."""
    members = group_members(list(items))
    rows = []
    for grp in GROUPS:
        gts, preds = _pool(items, members[grp])
        c50, cs, bj = (score(gts, preds, rule) for rule in ("centre50", "centre_scaled", "iou>0.25"))
        coco = evaluate_detections(gts, preds, map_iou_thresholds={"AP@0.5": [0.5]}, pr_iou_thresholds=[0.5],
                                   max_dets=MAX_DETS)
        n_small = sum(int((((g[:, 3] - g[:, 1]) * (g[:, 4] - g[:, 2])) < 32 ** 2).sum()) for g in gts.values())
        rows.append({
            "model": model, "stage": stage, "run": run, "group": grp,
            "videos": len(members[grp]), "frames": len(gts), "flies": c50["n_gt"],
            "Roosjen PR-AUC (50 px)": round(c50["AP"], 3),
            "Roosjen PR-AUC (0.66 sqrt(wh))": round(cs["AP"], 3),
            "Bjerge F1 (IoU>0.25)": round(bj["F1"], 3), "Bjerge P": round(bj["P"], 3),
            "Bjerge R": round(bj["R"], 3), "Bjerge conf": round(bj["conf"], 3),
            "Onal AP50 small": round(coco["average_precision"]["AP@0.5"]["small"], 3),
            "small flies": n_small,
            "Ours AP50 (IoU>=0.5)": round(coco["average_precision"]["AP@0.5"]["all"], 3),
        })
    return rows
