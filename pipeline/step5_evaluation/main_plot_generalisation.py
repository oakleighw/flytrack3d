"""Figure: AP50 per recording condition as the training data changes, one line per model.

From the IDE: edit the SETTINGS block below and press Run (or F5).
From the command line, flags override the settings:
    python pipeline/step5_evaluation/main_plot_generalisation.py                                   # every run in output/
    python pipeline/step5_evaluation/main_plot_generalisation.py --config configs/figures.paper8.json   # the paper

One panel per condition of the config's generalisation.conditions (Control, C04, C02, C03), all on
the same y range so their difficulty can be compared; x = DS1, DS2 unpruned, DS2 pruned. Each value
is the AP50 of one COCO evaluation pooled over every frame of the condition's videos (the run's
domain_split group), not an average of per-video scores. ds1_source picks the run plotted at DS1
(for the YOLO models the DS1 run with the DS2 settings). Reads the saved metrics only (see
detection/figure_runs.py); writes <name>.pdf / .png / .csv to the config's save_dir.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # the repository root
sys.path.insert(0, str(ROOT))                # so the project packages import when this file is run directly

from common.config import load_config  # noqa: E402
from detection.figure_runs import (check_against, check_test_sets, figure_settings, load_runs, series,  # noqa: E402
                                   warn, write_csv)
from visualise.charts import paper_figures as pf  # noqa: E402

# ============================================================================ SETTINGS
CONFIG_PATH = ROOT / "configs" / "figures.json"   # figures.paper8.json = the paper's 12 runs
# =====================================================================================


def plot_generalisation(runs, s: dict, save_dir: Path) -> list[Path]:
    name, g = s["names"]["generalisation"], s["generalisation"]
    stages, conditions = g["stages"], g["conditions"]

    def x_of(run) -> int | None:
        """Where a run is plotted: the x stage whose source (ds1_source, else itself) is its stage."""
        for i, x in enumerate(stages):
            source = g["ds1_source"].get(run.model, x) if x == "DS1" else x
            if source == run.stage:
                return i
        return None

    runs = [r for r in runs if r.model in g["models"] and x_of(r) is not None]
    kept = []
    for r in runs:   # runs scored before the control vs cladding groups existed have none of them
        missing = [c["group"] for c in conditions if c["group"] not in r.groups]
        if len(missing) == len(conditions):
            warn(f"{name}: left out {r.folder} ({r.model_key}): it has none of the condition groups")
            continue
        if missing:
            warn(f"{name}: {r.folder} ({r.model_key}) has no {', '.join(repr(m) for m in missing)} group; "
                 f"no point in those panels")
        kept.append(r)
    runs = kept
    check_test_sets(runs, name)
    lines = series(runs)
    pf.setup(s["font_pt"])
    fig, axes = pf.new_figure(len(conditions), s["width_in"], s["height_in"], sharey=True)
    values = []
    for ax, letter, cond in zip(axes, "abcdefghij", conditions):
        group = cond["group"]
        for line in lines:
            points = {}
            for r in line.runs:
                if group not in r.groups:   # warned about above
                    continue
                points[x_of(r)] = r.groups[group]
                values.append(dict(figure=name, panel=letter, metric=group, model=r.model, x_stage=stages[x_of(r)],
                                   stage=r.stage, value=r.groups[group], folder=r.folder, model_key=r.model_key,
                                   label=r.label, test_videos=len(r.test_set), frames=r.group_frames[group]))
            if points:
                pf.plot_series(ax, points, line.model, line.duplicate)
        pf.stage_axis(ax, stages, s["tick_labels"])
        pf.panel_title(ax, letter, cond["title"])
    axes[0].set_ylim(*pf.padded_limits([v["value"] for v in values], step=0.1))   # shared by every panel
    axes[0].set_ylabel("AP50")
    pf.shared_legend(fig, [pf.legend_handle(line.model, line.duplicate) for line in lines],
                     [line.label for line in lines])
    problems = pf.layout_problems(fig, s["font_pt"])
    for p in problems:
        print(f"LAYOUT PROBLEM: {p}")
    paths = pf.save(fig, save_dir, name, s["dpi"])
    write_csv(save_dir / f"{name}.csv", values)
    check_against(values, (s.get("paper_check") or {}).get("generalisation"), [c["group"] for c in conditions], name)
    return paths + [save_dir / f"{name}.csv"]


def main():
    parser = argparse.ArgumentParser(description="AP50 per recording condition by training stage, one line per model.")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    args = parser.parse_args()
    config = load_config(args.config)
    s, output_dir, save_dir = figure_settings(config)
    runs = load_runs(s, output_dir, save_dir, [c["group"] for c in s["generalisation"]["conditions"]])
    for path in plot_generalisation(runs, s, save_dir):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
