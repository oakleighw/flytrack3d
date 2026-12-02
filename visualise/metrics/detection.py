"""2D detector metrics as text: the per-model report, the side-by-side comparison and the
per-input table of a batch run (results as computed by detection.metrics)."""

from __future__ import annotations


def fmt(v: float) -> str:
    return "  n/a " if v is None or v < 0 else f"{v:.4f}"


AP_COL = 13   # width of an AP column ("mAP@0.5:0.95" plus a space)


def pr_conf_text(results: dict) -> str:
    """The confidence P/R/F1 were taken at, e.g. "conf >= 0.25"."""
    conf = results["settings"]["pr_conf"]
    return "every saved box" if conf is None else f"conf >= {conf:g}"


def ap_values(results: dict) -> list[float]:
    """The all-sizes value of each AP metric, in config order. By position rather than by name, as
    one input of a batch can be single-class ("AP@...") while the pooled result is not ("mAP@...")."""
    return [by_area["all"] for by_area in results["average_precision"].values()]


def pr_iou_key(results: dict) -> str:
    """IoU threshold used for headline P/R/F1: 0.5 if evaluated, else the last one."""
    pr = results["precision_recall"]
    return "IoU@0.5" if "IoU@0.5" in pr else list(pr)[-1]


def format_model_report(name: str, info: dict, results: dict, class_names: dict) -> str:
    cfg = info["model_config"]
    timing = info["timing"]
    lines = [
        "=" * 78,
        f" MODEL: {name}",
        "=" * 78,
        f"  type/model_type : {cfg.get('type', 'sahi')} / {cfg.get('model_type', '-')}",
        f"  weights         : {cfg.get('model_path')}",
        f"  inference conf  : {cfg.get('confidence_threshold')}  (every box at or above it is saved; "
        f"AP uses them all)",
    ]
    if cfg.get("type", "sahi") == "sahi":
        lines.append(
            f"  slicing         : {cfg.get('slice_width')}x{cfg.get('slice_height')}, overlap "
            f"{cfg.get('overlap_width_ratio')}/{cfg.get('overlap_height_ratio')}, "
            f"post {cfg.get('postprocess_type')}/{cfg.get('postprocess_match_metric')}"
            f"@{cfg.get('postprocess_match_threshold')}, full-frame pass={cfg.get('perform_standard_pred')}"
        )
    lines += [
        f"  predictions     : {info['prediction_source']}  (cache key {info['cache_key']})",
        f"  speed           : {timing.get('ms_per_frame')} ms/frame, {timing.get('fps')} FPS "
        f"over {timing.get('frames')} frames",
        f"  total dets      : {results['settings']['predictions']}",
        "",
        f"  {'Mean average precision' if results['settings']['gt_classes'] > 1 else 'Average precision'} "
        f"(COCO 101-pt, maxDets={results['settings']['max_dets_per_image']}; over every saved box, "
        f"whole precision-recall curve)",
    ]
    areas = list(next(iter(results["average_precision"].values())).keys())
    lines.append("  " + f"{'':<14}" + "".join(f"{a:>10}" for a in areas))
    for map_name, by_area in results["average_precision"].items():
        lines.append("  " + f"{map_name:<14}" + "".join(f"{fmt(by_area[a]):>10}" for a in areas))

    lines += ["", f"  Precision / recall (all sizes). at conf = the operating point ({pr_conf_text(results)}, "
                  f"evaluation.pr_conf_threshold);",
              "  best F1 = the confidence that maximises F1 over every saved box"]
    lines.append("  " + f"{'':<22}{'conf':>7}{'P':>9}{'R':>9}{'F1':>9}{'TP':>8}{'FP':>8}{'FN':>8}")
    for iou_name, d in results["precision_recall"].items():
        for label, key in (("at conf", "at_conf"), ("best F1", "best_f1")):
            r = d[key]
            lines.append(
                "  " + f"{iou_name + ' ' + label:<22}{r['conf']:>7.3f}{r['precision']:>9.4f}"
                f"{r['recall']:>9.4f}{r['f1']:>9.4f}{r['tp']:>8}{r['fp']:>8}{r['fn']:>8}"
            )

    if len(results["per_class"]) > 1:
        lines += ["", "  Per-class AP (all sizes)"]
        ap_names = list(next(iter(results["per_class"].values())))
        lines.append("  " + f"{'class':<20}" + "".join(f"{m:>14}" for m in ap_names))
        for c, v in results["per_class"].items():
            label = class_names.get(int(c), c)
            lines.append("  " + f"{str(label):<20}" + "".join(f"{fmt(v[m]['all']):>14}" for m in ap_names))
    return "\n".join(lines)


def format_comparison(all_results: dict) -> str:
    """One-line-per-model summary for quick side-by-side comparison."""
    if len(all_results) < 2:
        return ""
    first = next(iter(all_results.values()))["precision_recall"]
    pr_key = "IoU@0.5" if "IoU@0.5" in first else list(first)[-1]
    tag = pr_key.replace("IoU@", "@")
    cols = [(f"P{tag}", lambda r: r["precision_recall"][pr_key]["at_conf"]["precision"]),
            (f"R{tag}", lambda r: r["precision_recall"][pr_key]["at_conf"]["recall"])]
    for i, m in enumerate(next(iter(all_results.values()))["average_precision"]):
        cols.append((m, lambda r, i=i: ap_values(r)[i]))
    first_res = next(iter(all_results.values()))
    lines = ["=" * 78, f" COMPARISON (all sizes; P/R at {pr_conf_text(first_res)}; AP over every saved box)", "=" * 78,
             "  " + f"{'model':<24}" + "".join(f"{c:>{10 if i < 2 else AP_COL}}" for i, (c, _) in enumerate(cols))]
    for name, r in all_results.items():
        lines.append("  " + f"{name:<24}"
                     + "".join(f"{fmt(f(r)):>{10 if i < 2 else AP_COL}}" for i, (_, f) in enumerate(cols)))
    return "\n".join(lines)


def format_batch_table(item_results: dict[str, dict], pooled: dict, item_sizes: dict[str, tuple]) -> str:
    """Per-input breakdown for each model, with the pooled result as the last row."""
    first_res = next(iter(pooled.values()))
    lines = ["=" * 78, f" PER-INPUT RESULTS (all sizes; P/R/F1 at {pr_conf_text(first_res)}; AP over every saved box)",
             "=" * 78]
    width = max(len(n) for n in [*item_results, "ALL (pooled)"]) + 2
    for model, pooled_res in pooled.items():
        pr_key = pr_iou_key(pooled_res)
        tag = pr_key.replace("IoU@", "@")
        map_names = list(pooled_res["average_precision"])
        lines += ["", f"  {model}",
                  "  " + f"{'input':<{width}}{'frames':>7}{'GT':>7}" + f"{'P' + tag:>9}{'R' + tag:>9}"
                  f"{'F1' + tag:>9}" + "".join(f"{m:>{AP_COL}}" for m in map_names)]
        rows = [(n, r[model], item_sizes[n]) for n, r in item_results.items() if model in r]
        rows.append(("ALL (pooled)", pooled_res, item_sizes["ALL (pooled)"]))
        for i, (name, r, (frames, gt)) in enumerate(rows):
            if i == len(rows) - 1:
                lines.append("  " + "-" * (width + 41 + AP_COL * len(map_names)))
            at = r["precision_recall"][pr_key]["at_conf"]
            lines.append("  " + f"{name:<{width}}{frames:>7}{gt:>7}{fmt(at['precision']):>9}"
                         f"{fmt(at['recall']):>9}{fmt(at['f1']):>9}"
                         + "".join(f"{fmt(v):>{AP_COL}}" for v in ap_values(r)))
    return "\n".join(lines)


def headline(name: str, info: dict, results: dict) -> str:
    """One-line result for the terminal during batch runs."""
    pr_key = pr_iou_key(results)
    at = results["precision_recall"][pr_key]["at_conf"]
    tag = pr_key.replace("IoU@", "@")
    maps = "  ".join(f"{m} {fmt(v['all'])}" for m, v in results["average_precision"].items())
    return (f"    {name:<28} P{tag} {fmt(at['precision'])}  R{tag} {fmt(at['recall'])}  "
            f"F1 {fmt(at['f1'])}  {maps}  [{info['timing'].get('ms_per_frame')} ms/frame, "
            f"{'cached' if info['prediction_source'] != 'inference' else 'inference'}]")


def format_domain_table(split: dict, group_results: dict[str, dict], group_sizes: dict[str, dict],
                        pattern: str, group_status: dict[str, dict] | None = None,
                        days: dict[str, str | None] | None = None) -> str:
    """Control vs cladding section of a batch run (see detection.test_domains): which inputs are in
    which group for each model, WARNINGs for inputs seen in training, and the pooled AP of each group.
    group_results = {model: {group label: results}}, group_sizes = {model: {label: (inputs, frames, GT)}},
    group_status = {model: {label: status}} of the pooled domain / day groups, days = {input: day label}."""
    days = days or {}
    lines = ["=" * 78, " CONTROL vs CLADDING (each group pooled; all sizes; AP over every saved box)", "=" * 78,
             f"  Domain     : cladding = input name matches '{pattern}' (evaluation.cladding_pattern); "
             "control = the rest",
             "  Same day   : the model's training data has the same recording at another time, or another "
             "recording of the same experiment day by its label, e.g. c02, not the filename date (unseen frames)",
             "  SEEN       : the training data has frames of the same recording whose time overlaps; "
             "left out of the other groups",
             "  (all)      : Control (all) / Cladding (all) pool every input of the domain, unseen and same day",
             "  Day groups : every input of one experiment day pooled, by the trial label after ftN_ "
             "(ft3_c02_ -> C02, ft3_8_ -> Day 8), never the filename date", ""]
    header_len = len(lines)
    seen = [(n, m, d) for n, item in split["inputs"].items() for m, (s, d) in item["status"].items() if s == "seen"]
    for n, m, d in seen:
        lines.append(f"  WARNING: {n} is SEEN in the training data of {m} ({d})")
    for m, err in split["errors"].items():
        lines.append(f"  WARNING: training data of {m} could not be read ({err}); its inputs count as unseen")
    for m, p in split["training_data"].items():
        if p is None and m not in split["errors"]:
            lines.append(f"  WARNING: training data of {m} not found (set training_data in its model config); "
                         "its inputs count as unseen")
    if len(lines) > header_len:
        lines.append("")

    width = max(len(n) for n in split["inputs"]) + 2
    dwidth = max([len("day")] + [len(d) for d in days.values() if d]) + 2
    lines.append("  " + f"{'input':<{width}}{'domain':<10}{'day':<{dwidth}}status per model")
    for n, item in split["inputs"].items():
        by_status: dict[str, list[str]] = {}
        for m, (s, _) in item["status"].items():
            by_status.setdefault(s, []).append(m)
        if len(by_status) == 1:
            text = f"{next(iter(by_status))} (all models)"
        else:
            text = " | ".join(f"{s}: {', '.join(ms)}" for s, ms in by_status.items())
        lines.append("  " + f"{n:<{width}}{item['domain']:<10}{days.get(n) or '-':<{dwidth}}{text}")
        details = {}
        for m, (s, d) in item["status"].items():
            if s in ("same_day", "seen") and d:
                details.setdefault(d, []).append(m)
        for d, ms in details.items():
            lines.append("  " + " " * (width + 10 + dwidth) + f"  {', '.join(ms)}: {d}")
    lines.append("")
    for m, p in split["training_data"].items():
        lines.append(f"  training data  {m}: {p or 'not found'}")

    labels = list(dict.fromkeys(label for g in group_results.values() for label in g))
    if not labels:
        return "\n".join(lines)
    first = next(r for g in group_results.values() for r in g.values())
    size_cells = [len("%d / %d / %d" % s) for sz in group_sizes.values() for s in sz.values()]
    col = max(AP_COL, max(len(lb) for lb in labels) + 2, max(size_cells, default=0) + 2)
    mwidth = max(24, max(len(m) for m in group_results) + 2)
    for i, map_name in enumerate(first["average_precision"]):
        lines += ["", "  " + f"{map_name:<{mwidth}}" + "".join(f"{lb:>{col}}" for lb in labels)]
        for m, groups in group_results.items():
            vals = [ap_values(groups[lb])[i] if lb in groups else None for lb in labels]
            lines.append("  " + f"{m:<{mwidth}}" + "".join(f"{fmt(v):>{col}}" for v in vals))
    lines += ["", "  " + f"{'inputs / frames / GT':<{mwidth}}" + "".join(f"{lb:>{col}}" for lb in labels)]
    for m, sizes in group_sizes.items():
        lines.append("  " + f"{m:<{mwidth}}" + "".join(
            f"{('%d / %d / %d' % sizes[lb]) if lb in sizes else '-':>{col}}" for lb in labels))
    if group_status:
        slabels = list(dict.fromkeys(lb for g in group_status.values() for lb in g))
        scol = max([col] + [len(s) + 2 for g in group_status.values() for s in g.values()])
        lines += ["", "  " + f"{'status (pooled groups)':<{mwidth}}" + "".join(f"{lb:>{scol}}" for lb in slabels)]
        for m, st in group_status.items():
            lines.append("  " + f"{m:<{mwidth}}" + "".join(f"{st.get(lb, '-'):>{scol}}" for lb in slabels))
    return "\n".join(lines)


def format_paper_rows(rows: list[dict], columns: list[str]) -> str:
    """PAPER ROWS section: the paper_rows.csv rows (3 d.p.), transposed so each model is a column."""
    lines = ["=" * 78, " PAPER ROWS (3 d.p.; same values as paper_rows.csv)", "=" * 78,
             "  AP50 / AP50:95 / APS / APM / APL (AP50:95 by size) / FPS: all inputs pooled. FPS: frames / inference "
             "seconds, from the run that made the predictions",
             "  Control (all), Cladding (all) and day groups: AP50 and AP50:95 pooled over the group "
             "(SEEN inputs left out); <group> status: unseen / same_day as in the section above",
             "  BestF1@0.5: the confidence with the best F1 at IoU 0.5, and P, R, F1 there", ""]
    fields = [c for c in columns if c != "model"]
    width = max(len(c) for c in fields) + 2
    col = max(len(r["model"]) for r in rows) + 2
    cell = lambda v: "-" if v in ("", None) else str(v)
    lines.append("  " + f"{'':<{width}}" + "".join(f"{r['model']:>{col}}" for r in rows))
    for c in fields:
        lines.append("  " + f"{c:<{width}}" + "".join(f"{cell(r.get(c)):>{col}}" for r in rows))
    return "\n".join(lines)
