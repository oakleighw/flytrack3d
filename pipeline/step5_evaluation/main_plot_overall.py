"""Figure: detection scores on the whole (pooled) test set, by training stage, one line per model.

From the IDE: edit the SETTINGS block below and press Run (or F5).
From the command line, flags override the settings:
    python pipeline/step5_evaluation/main_plot_overall.py                                   # every run in output/
    python pipeline/step5_evaluation/main_plot_overall.py --config configs/figures.paper8.json   # the paper

One panel per metric of the config's overall.metrics (AP50, AP50:95, best F1), each with its own y
range; x = DS1, DS1 (DS2 settings), DS2 unpruned, DS2 pruned. A model with no run at a stage is
bridged by a dashed line (RT-DETRv2 had no settings to change); a model with one run is one marker
(DINO). Reads the saved metrics only (see detection/figure_runs.py); writes <name>.pdf / .png / .csv
to the config's save_dir (default output/evaluation_figures/).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # the repository root
sys.path.insert(0, str(ROOT))                # so the project packages import when this file is run directly

from common.config import load_config  # noqa: E402
from detection.figure_runs import (STAGES, check_against, check_test_sets, figure_settings, load_runs,  # noqa: E402
                                   series, write_csv)
from visualise.charts import paper_figures as pf  # noqa: E402

# ============================================================================ SETTINGS
CONFIG_PATH = ROOT / "configs" / "figures.json"   # figures.paper8.json = the paper's 12 runs
# =====================================================================================


def plot_overall(runs, s: dict, save_dir: Path) -> list[Path]:
    name, metrics = s["names"]["overall"], s["overall"]["metrics"]
    check_test_sets(runs, name)
    lines = series(runs)
    pf.setup(s["font_pt"])
    fig, axes = pf.new_figure(len(metrics), s["width_in"], s["height_in"])
    values = []
    for ax, letter, m in zip(axes, "abcdefghij", metrics):
        for line in lines:
            pf.plot_series(ax, {STAGES.index(r.stage): r.scores[m["key"]] for r in line.runs},
                           line.model, line.duplicate)
            values += [dict(figure=name, panel=letter, metric=m["key"], model=r.model, x_stage=r.stage,
                            stage=r.stage, value=r.scores[m["key"]], folder=r.folder, model_key=r.model_key,
                            label=r.label, test_videos=len(r.test_set), frames=r.frames) for r in line.runs]
        ax.set_ylim(*pf.padded_limits([v["value"] for v in values if v["metric"] == m["key"]], step=0.05))
        pf.stage_axis(ax, list(STAGES), s["tick_labels"])
        pf.panel_title(ax, letter, m["title"])
    pf.shared_legend(fig, [pf.legend_handle(line.model, line.duplicate) for line in lines],
                     [line.label for line in lines])
    problems = pf.layout_problems(fig, s["font_pt"])
    for p in problems:
        print(f"LAYOUT PROBLEM: {p}")
    paths = pf.save(fig, save_dir, name, s["dpi"])
    write_csv(save_dir / f"{name}.csv", values)
    check_against(values, (s.get("paper_check") or {}).get("overall"), [m["key"] for m in metrics], name)
    return paths + [save_dir / f"{name}.csv"]


def main():
    parser = argparse.ArgumentParser(description="Overall detection scores by training stage, one line per model.")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    args = parser.parse_args()
    s, output_dir, save_dir = figure_settings(load_config(args.config))
    runs = load_runs(s, output_dir, save_dir)
    for path in plot_overall(runs, s, save_dir):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
