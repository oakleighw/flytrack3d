"""How much a batch's pooled AP depends on how the test set is made up (evaluation.robustness).

The pooled AP of a batch (the ALL row, and every group of the control vs cladding section) is one
precision-recall curve over every frame of its inputs, so each input counts in proportion to its
number of ground-truth boxes. Two things follow, and this section measures both:

1. One input with many boxes can dominate the pooled AP. Per model and group it reports, next to
   the pooled AP (the main evaluation's value):
     balanced   pooled AP with every input weighted to the same share of the ground truth (each
                frame's detections and boxes count 1 / that input's box count), so every video
                counts equally but AP is still one curve over all of them
     mean       the plain mean of the inputs' own AP (min-max over the inputs alongside)
   and, for all inputs, the pooled AP with each input left out in turn (leave-one-input-out).
2. A group with few boxes (one short clip) gives a noisy AP. Every pooled and balanced AP gets a
   confidence interval from a stratified moving-block bootstrap: within each input, the frames are
   cut into consecutive blocks of `block_frames` (consecutive frames of a video are not independent,
   so frames are not resampled one by one), and each replicate redraws as many blocks as the input
   has, with replacement. Inputs are never mixed, so every replicate keeps the group's make-up.

Extra groups can be named by a regex on the input name (`groups`), e.g. the cladding days that no
model trained on. Inputs that are SEEN by a model (control vs cladding section) are left out of
these, as of every other group.

The AP is computed the same way as detection.metrics.evaluate_detections ("all" size range): the
per-image matching is the same code, and the pooled curve of a set of frames is rebuilt from
per-detection weights (0 = frame left out, 2 = frame drawn twice, ...). The pooled and group values
are checked against the main evaluation every run; a mismatch is printed as a WARNING.

Settings (evaluation.robustness):
    bootstrap      replicates (default 1000)
    block_frames   bootstrap block length in frames (default 100 = 1 s at 100 fps)
    ci             interval coverage (default 0.95)
    seed           random seed (default 0), so a run is repeatable
    groups         {label: regex on the input name}, extra pooled groups
"""

from __future__ import annotations

import re
import time

import numpy as np

from .metrics import REC_THRS, _box_area, _match, box_iou

DEFAULTS = {"bootstrap": 1000, "block_frames": 100, "ci": 0.95, "seed": 0, "groups": {}}
ALL_LABEL = "ALL"


# ----------------------------------------------------------------------------- curves

class _Curves:
    """Every detection of one model over all frames, in the order evaluate_detections ranks them,
    with its TP / FP flag per IoU threshold, and the ground-truth count per frame."""

    def __init__(self, keys: list[str], gts: dict, preds: dict, thrs: np.ndarray, area: tuple, max_dets: int):
        lo, hi = area
        empty_gt, empty_dt = np.zeros((0, 5)), np.zeros((0, 6))
        scores, frame, m_all, ig_all = [], [], [], []
        self.n_gt = np.zeros(len(keys))
        for fi, k in enumerate(keys):
            g_all, d = gts.get(k, empty_gt), preds.get(k, empty_dt)
            g = g_all[:, 1:5]
            if len(g) == 0 and len(d) == 0:
                continue
            d = d[np.argsort(-d[:, 4], kind="mergesort")][:max_dets]
            ious = box_iou(d[:, :4], g)
            g_area, d_area = _box_area(g), _box_area(d[:, :4])
            g_ig = (g_area < lo) | (g_area > hi)
            order = np.argsort(g_ig, kind="mergesort")
            dt_m, dt_ig = _match(ious[:, order], g_ig[order], thrs)
            dt_ig |= ~dt_m & ((d_area < lo) | (d_area > hi))[None, :]
            scores.append(d[:, 4])
            frame.append(np.full(len(d), fi))
            m_all.append(dt_m)
            ig_all.append(dt_ig)
            self.n_gt[fi] = int((~g_ig).sum())
        T = len(thrs)
        s = np.concatenate(scores) if scores else np.zeros(0)
        f = np.concatenate(frame) if frame else np.zeros(0, int)
        m = np.concatenate(m_all, axis=1) if m_all else np.zeros((T, 0), bool)
        ig = np.concatenate(ig_all, axis=1) if ig_all else np.zeros((T, 0), bool)
        order = np.argsort(-s, kind="mergesort")  # ties keep frame order, as evaluate_detections does
        tp, fp = (m & ~ig)[:, order], (~m & ~ig)[:, order]
        # Detections ranked after the last true positive (at any IoU) only add false positives at the
        # end of every curve, which never changes the interpolated AP of any subset or weighting.
        any_tp = np.flatnonzero(tp.any(axis=0))
        end = int(any_tp[-1]) + 1 if len(any_tp) else 0
        self.frame = f[order][:end]
        self.tp, self.fp = tp[:, :end], fp[:, :end]

    def subset(self, frame_mask: np.ndarray) -> "_Subset":
        keep = frame_mask[self.frame]
        return _Subset(self.frame[keep], self.tp[:, keep], self.fp[:, keep])


class _Subset:
    def __init__(self, frame, tp, fp):
        self.frame = frame
        # No ignored detection (every one is TP or FP at every IoU, as for the "all" size range):
        # the FP sums are then (all detections) - (TP), one cumsum instead of one per threshold.
        self.no_ignored = bool((tp | fp).all())
        self.tp = tp.astype(np.float32)
        self.fp = None if self.no_ignored else fp.astype(np.float32)


def _ap_per_threshold(sub: _Subset, det_w: np.ndarray, n_gt: float) -> np.ndarray:
    """101-point interpolated AP per IoU threshold of a weighted pooled curve (weights of 1 give
    exactly detection.metrics._average_precision; a weight of 0 leaves the curve's AP as if the
    detection were not there)."""
    T = sub.tp.shape[0]
    if n_gt <= 0:
        return np.full(T, -1.0)
    if not (det_w > 0).any():
        return np.zeros(T)
    w = det_w.astype(np.float32)
    tp_c = np.cumsum(sub.tp * w, axis=1, dtype=np.float64)  # float64 sums: recall exact at the thresholds
    if sub.no_ignored:
        fp_c = np.cumsum(w, dtype=np.float64)[None, :] - tp_c
    else:
        fp_c = np.cumsum(sub.fp * w, axis=1, dtype=np.float64)
    rc = tp_c / n_gt
    pr = tp_c / np.maximum(tp_c + fp_c, np.spacing(1))
    pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
    out = np.zeros(T)
    for t in range(T):
        inds = np.searchsorted(rc[t], REC_THRS, side="left")
        valid = inds < pr.shape[1]
        q = np.zeros(len(REC_THRS))
        q[valid] = pr[t, inds[valid]]
        out[t] = q.mean()
    return out


def _metric_aps(ap_t: np.ndarray, metric_idx: dict[str, list[int]]) -> dict[str, float]:
    out = {}
    for name, idx in metric_idx.items():
        v = [ap_t[i] for i in idx if ap_t[i] >= 0]
        out[name] = float(np.mean(v)) if v else -1.0
    return out


# ----------------------------------------------------------------------------- one group

def _weights(sub: _Subset, frame_w: np.ndarray) -> np.ndarray:
    return frame_w[sub.frame]


def _balance(frame_w: np.ndarray, n_gt: np.ndarray, input_frames: list[np.ndarray]) -> np.ndarray:
    """frame weights scaled so every input carries the same share of the (weighted) ground truth;
    the total stays the same. Inputs with no ground truth keep their weight."""
    gt_in = [float((frame_w[f] * n_gt[f]).sum()) for f in input_frames]
    total, k = sum(gt_in), sum(g > 0 for g in gt_in)
    out = frame_w.copy()
    for f, g in zip(input_frames, gt_in):
        if g > 0:
            out[f] = frame_w[f] * (total / k) / g
    return out


def _evaluate_group(curves: _Curves, input_frames: list[np.ndarray], metric_idx: dict, settings: dict,
                    rng: np.random.Generator) -> dict:
    F = len(curves.n_gt)
    mask = np.zeros(F, bool)
    for f in input_frames:
        mask[f] = True
    sub = curves.subset(mask)
    base_w = mask.astype(float)

    def point(frame_w):
        return _metric_aps(_ap_per_threshold(sub, _weights(sub, frame_w), float((frame_w * curves.n_gt).sum())),
                           metric_idx)

    pooled = point(base_w)
    balanced = point(_balance(base_w, curves.n_gt, input_frames))

    # Stratified moving-block bootstrap: within each input, blocks of consecutive frames.
    L = max(1, int(settings["block_frames"]))
    blocks = [np.arange(len(f)) // L for f in input_frames]
    n_blocks = [int(b.max()) + 1 if len(b) else 0 for b in blocks]
    reps_p = {m: [] for m in metric_idx}
    reps_b = {m: [] for m in metric_idx}
    for _ in range(int(settings["bootstrap"])):
        fw = np.zeros(F)
        for f, b, nb in zip(input_frames, blocks, n_blocks):
            if nb:
                counts = np.bincount(rng.integers(0, nb, nb), minlength=nb)
                fw[f] = counts[b]
        for reps, w in ((reps_p, fw), (reps_b, _balance(fw, curves.n_gt, input_frames))):
            for m, v in point(w).items():
                reps[m].append(v)
    a = (1 - settings["ci"]) / 2

    def ci(vals):
        v = np.array([x for x in vals if x >= 0])
        return [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))] if len(v) else None

    return {"pooled": pooled, "balanced": balanced,
            "pooled_ci": {m: ci(v) for m, v in reps_p.items()},
            "balanced_ci": {m: ci(v) for m, v in reps_b.items()},
            "frames": int(mask.sum()), "gt": int(curves.n_gt[mask].sum())}


# ----------------------------------------------------------------------------- section

def _ap_of(results: dict, metric: str, area: str = "all") -> float | None:
    v = results.get("average_precision", {}).get(metric, {}).get(area)
    return None if v is None or v < 0 else float(v)


def _short(metric: str) -> str:
    iou = metric.split("@", 1)[-1]
    return {"0.5": "AP50", "0.5:0.95": "AP50:95", "0.2": "AP20", "0.75": "AP75"}.get(iou, metric)


def robustness_section(item_out: dict, item_keys: dict[str, list[str]], gts: dict, confs: dict[str, float],
                       pooled: dict, domain: dict | None, es: dict) -> dict:
    """Returns {"table": report text, "rows": csv rows, "json": everything}. See the module docstring."""
    settings = {**DEFAULTS, **(es["robustness"] if isinstance(es["robustness"], dict) else {})}
    rng_seed = int(settings["seed"])

    thr_sets = es["map_iou_thresholds"]
    all_thrs = sorted({round(t, 4) for ts in thr_sets.values() for t in ts})
    thrs = np.array(all_thrs)
    t_index = {t: i for i, t in enumerate(all_thrs)}
    any_model = next(iter(pooled.values()))["results"]
    metric_names = list(any_model["average_precision"])  # "AP@0.5" ... as the main evaluation names them
    if any_model["settings"]["gt_classes"] > 1:
        raise ValueError("the robustness section supports one class only")
    metric_idx = {name: [t_index[round(t, 4)] for t in ts] for name, ts in zip(metric_names, thr_sets.values())}
    shown = [m for m in metric_names if _short(m) in ("AP50", "AP50:95")] or metric_names[:2]

    inputs = list(item_out)
    keys = sorted(k for n in inputs for k in item_keys[n])
    index = {k: i for i, k in enumerate(keys)}
    input_frames = {n: np.array(sorted(index[k] for k in item_keys[n]), dtype=int) for n in inputs}
    gt_per_input = {n: int(sum(len(gts[k]) for k in item_keys[n])) for n in inputs}
    total_gt = sum(gt_per_input.values())
    area = tuple(es["area_ranges"]["all"])

    lines = ["=" * 78, " ROBUSTNESS OF THE POOLED AP (how the test set is made up)", "=" * 78,
             "  pooled    : one PR curve over the group's frames, as the main evaluation (each input counts in",
             "              proportion to its ground-truth boxes)",
             "  balanced  : pooled with every input weighted to the same share of the ground truth",
             "  mean      : plain mean of the inputs' own AP, with (min-max) over the inputs",
             f"  [CI]      : {settings['ci']:.0%} interval, stratified moving-block bootstrap ({settings['bootstrap']} "
             f"replicates, blocks of {settings['block_frames']} consecutive frames within each input, seed {rng_seed})",
             "  Groups as in the control vs cladding section (SEEN inputs left out), plus ALL and the extra groups",
             f"  ({', '.join(settings['groups']) or 'none'}).", "",
             "  Ground truth per input (share of all inputs)"]
    w = max(len(n) for n in inputs)
    for n in inputs:
        lines.append(f"    {n:<{w}}  {len(item_keys[n]):>6} frames  {gt_per_input[n]:>6} GT  "
                     f"{gt_per_input[n] / total_gt:6.1%}")
    lines.append(f"    {'ALL':<{w}}  {len(keys):>6} frames  {total_gt:>6} GT  100.0%")

    rows, js = [], {"settings": settings, "gt_per_input": gt_per_input, "models": {}}
    for model in pooled:
        t0 = time.perf_counter()
        preds = {k: v for n in inputs for k, v in item_out[n][model]["preds"].items()}
        curves = _Curves(keys, gts, preds, thrs, area, es["max_dets_per_image"])
        rng = np.random.default_rng(rng_seed)

        groups: dict[str, list[str]] = {ALL_LABEL: inputs}
        refs: dict[str, dict] = {ALL_LABEL: pooled[model]["results"]}
        seen = set()
        if domain:
            groups.update(domain.get("group_inputs", {}).get(model, {}))
            refs.update(domain["groups"].get(model, {}))
            seen = {n for n in inputs if domain["split"]["inputs"][n]["status"][model][0] == "seen"}
        for label, pattern in settings["groups"].items():
            members = [n for n in inputs if re.search(pattern, n) and n not in seen]
            if members:
                groups[label] = members

        res, check, done = {}, 0.0, {}
        for label, members in groups.items():
            same = tuple(sorted(members))  # e.g. "Control" and "Control (all)": computed once
            if same not in done:
                done[same] = _evaluate_group(curves, [input_frames[n] for n in members], metric_idx, settings, rng)
            r = dict(done[same])
            per_input = {n: {m: _ap_of(item_out[n][model]["results"], m) for m in metric_names} for n in members}
            r["inputs"] = members
            r["mean"] = {m: (float(np.mean(v)) if (v := [p[m] for p in per_input.values() if p[m] is not None])
                             else None) for m in metric_names}
            r["min_max"] = {m: ([min(v), max(v)] if (v := [p[m] for p in per_input.values() if p[m] is not None])
                                else None) for m in metric_names}
            if label in refs:
                for m in metric_names:
                    ref = _ap_of(refs[label], m)
                    if ref is not None and r["pooled"][m] >= 0:
                        check = max(check, abs(ref - r["pooled"][m]))
            res[label] = r

        # Leave one input out (ALL): the pooled AP without each input.
        loo = {}
        for n in inputs:
            rest = [input_frames[o] for o in inputs if o != n]
            if not rest:
                continue
            mask = np.zeros(len(keys), bool)
            for f in rest:
                mask[f] = True
            sub = curves.subset(mask)
            fw = mask.astype(float)
            loo[n] = _metric_aps(_ap_per_threshold(sub, fw[sub.frame], float((fw * curves.n_gt).sum())), metric_idx)
        js["models"][model] = {"groups": res, "leave_one_out": loo, "check_max_abs_diff": check,
                               "seconds": round(time.perf_counter() - t0, 1)}

        # ---- text
        lines += ["", f"  {model}   (check against the main evaluation: max |diff| {check:.1e}"
                  + ("" if check < 1e-6 else "  WARNING: does not match") + ")"]
        cols = []
        for m in shown:
            s = _short(m)
            cols += [f"{s} pooled [CI]", f"{s} balanced [CI]", f"{s} mean (min-max)"]
        lw = max(len(lb) for lb in res) + 2
        lines.append(f"    {'group':<{lw}}{'inputs/frames/GT':>18}  " + "  ".join(f"{c:>24}" for c in cols))

        def fmt_ci(v, c):
            return f"{v:.3f} [{c[0]:.3f}-{c[1]:.3f}]" if v is not None and v >= 0 and c else "-"

        for label, r in res.items():
            cells = []
            row = {"model": model, "group": label, "inputs": len(r["inputs"]), "frames": r["frames"], "GT": r["gt"]}
            for m in shown:
                s = _short(m)
                mm = r["min_max"][m]
                cells += [fmt_ci(r["pooled"][m], r["pooled_ci"][m]), fmt_ci(r["balanced"][m], r["balanced_ci"][m]),
                          f"{r['mean'][m]:.3f} ({mm[0]:.3f}-{mm[1]:.3f})" if r["mean"][m] is not None else "-"]
                row.update({f"{s} pooled": round(r["pooled"][m], 4),
                            f"{s} pooled CI lo": round(r["pooled_ci"][m][0], 4) if r["pooled_ci"][m] else "",
                            f"{s} pooled CI hi": round(r["pooled_ci"][m][1], 4) if r["pooled_ci"][m] else "",
                            f"{s} balanced": round(r["balanced"][m], 4),
                            f"{s} balanced CI lo": round(r["balanced_ci"][m][0], 4) if r["balanced_ci"][m] else "",
                            f"{s} balanced CI hi": round(r["balanced_ci"][m][1], 4) if r["balanced_ci"][m] else "",
                            f"{s} mean of inputs": round(r["mean"][m], 4) if r["mean"][m] is not None else "",
                            f"{s} min input": round(mm[0], 4) if mm else "",
                            f"{s} max input": round(mm[1], 4) if mm else ""})
            sizes = f"{len(r['inputs'])}/{r['frames']}/{r['gt']}"
            lines.append(f"    {label:<{lw}}{sizes:>18}  " + "  ".join(f"{c:>24}" for c in cells))
            rows.append(row)

        if loo:
            all_r = res[ALL_LABEL]["pooled"]
            lines += ["", "    Leave one input out (ALL pooled without it; change vs ALL)"]
            for n, v in loo.items():
                lines.append(f"      {n:<{w}}  " + "   ".join(
                    f"{_short(m)} {v[m]:.3f} ({v[m] - all_r[m]:+.3f})" for m in shown))
            for m in shown:
                vals = {n: v[m] for n, v in loo.items()}
                n_max = max(vals, key=lambda n: abs(vals[n] - all_r[m]))
                lines.append(f"      {_short(m)}: range {min(vals.values()):.3f}-{max(vals.values()):.3f}; "
                             f"largest change {vals[n_max] - all_r[m]:+.3f} without {n_max}")
                rows.append({"model": model, "group": f"ALL leave-one-out {_short(m)}",
                             f"{_short(m)} pooled": round(all_r[m], 4),
                             f"{_short(m)} LOO min": round(min(vals.values()), 4),
                             f"{_short(m)} LOO max": round(max(vals.values()), 4),
                             f"{_short(m)} LOO largest change": round(vals[n_max] - all_r[m], 4),
                             f"{_short(m)} LOO largest change input": n_max})
    return {"table": "\n".join(lines), "rows": rows, "json": js}
