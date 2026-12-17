"""Figure: how hard the flies are to see, as ground-truth crops of one fly per condition.

From the IDE: edit the SETTINGS block below and press Run (or F5).
From the command line, flags override the settings:
    python pipeline/step5_evaluation/main_plot_visibility.py --config configs/figures.visibility.json

Left, 2 x 4 small panels: a crop_px x crop_px crop of the original pixels around one ground-truth fly
per condition (the config's panels), centred on its box centre and all at the same scale, so their
sizes compare directly; above each, the condition and the box's width x height in pixels. Right, one
large square panel as tall as both rows: a zoom on one of them, with the box's width and height as
dimension lines just outside the fly. One scale bar, on the first panel. No boxes or borders. Each of
the config's outputs is one version: "titles" (condition and box size above each panel, the zoom
titled) or "letters" ((a) to (i) only, for the caption to name).

Pixels are shown as they are: no change of brightness, contrast or sharpness, enlarged by pixel
repetition (nearest neighbour). A panel with a full_frame is cropped from that raw video frame after
checking its dataset tile is an exact crop of it. Writes <name>.pdf / .png / .csv (the source and letter
of each panel) per output to the config's save_dir.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]   # the repository root
sys.path.insert(0, str(ROOT))                # so the project packages import when this file is run directly

from common.config import load_config  # noqa: E402
from visualise.charts import paper_figures as pf  # noqa: E402
from visualise.charts.dataset import INK, SURFACE  # noqa: E402

# ============================================================================ SETTINGS
CONFIG_PATH = ROOT / "configs" / "figures.visibility.json"
# =====================================================================================

UPSCALE = 768        # each crop is repeated up to about this many pixels, so the PDF keeps hard pixel edges
TITLE_PAD_PT = 2.0   # gap between a panel and its title
LETTER = "({})"      # panel letters of the "letters" version, as in the other paper figures


def label_path(image: Path) -> Path:
    """The YOLO label of a dataset image: the same path under labels/ with .txt."""
    parts = list(image.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    return Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")


def split_and_video(image: Path) -> tuple[str, str, str]:
    """(split, video, frame) from a dataset image path: a test clip folder, or a tile's file name."""
    parts = image.parts
    i = len(parts) - 1 - parts[::-1].index("images")
    split = parts[i + 1]
    if len(parts) - i > 3:   # images/test/<clip>/frame_NNNNNN.png
        return split, parts[i + 2], image.stem.replace("frame_", "")
    m = re.match(r"(?:ft2_3_fulldataset_18082026_)?(.*)_frame_(\d+_crop_\d+)$", image.stem)
    return split, m.group(1), m.group(2)


def read_frame(video: str, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Cannot read frame {index} of {video}")
    return frame


def load_panel(p: dict, crop_px: int) -> dict:
    """The panel's source image (BGR), its box in that image's pixels and where its pixels come from."""
    image = Path(p["image"])
    img = cv2.imread(str(image))
    if img is None:
        raise SystemExit(f"Panel {p['id']}: cannot read {image}")
    lines = [ln.split() for ln in label_path(image).read_text().splitlines() if ln.strip()]
    _, xc, yc, w, h = (float(v) for v in lines[p["box_index"]][:5])
    H, W = img.shape[:2]
    box = dict(cx=xc * W, cy=yc * H, w=w * W, h=h * H)
    split, video, frame = split_and_video(image)
    info = dict(id=p["id"], condition=p["title"], split=split, video=video, frame=frame, box_index=p["box_index"],
                dataset_image=str(image), label_file=str(label_path(image)), dataset_image_size=f"{W}x{H}",
                full_frame_video="", full_frame_index="", tile_offset_in_full_frame="")
    if W > 640 or H > 640:
        info["pixels_from"] = "full frame (test clip)"
    elif p.get("full_frame"):
        ff = p["full_frame"]
        full = read_frame(ff["video"], ff["frame"])
        m = cv2.matchTemplate(full, img, cv2.TM_SQDIFF)
        err, _, (ox, oy), _ = cv2.minMaxLoc(m)
        if err != 0:
            raise SystemExit(f"Panel {p['id']}: the tile is not an exact crop of frame {ff['frame']} of {ff['video']} "
                             f"(best mean squared difference {err / img.size:.2f}).")
        box["cx"] += ox
        box["cy"] += oy
        img = full
        info.update(pixels_from="full frame (raw video; tile verified pixel-identical)", full_frame_video=ff["video"],
                    full_frame_index=ff["frame"], tile_offset_in_full_frame=f"{ox},{oy}")
    else:
        info["pixels_from"] = "640x640 dataset tile, original pixels (no source video available)"
    return dict(img=img, box=box, info=info)


def crop(panel: dict, size: int) -> tuple[np.ndarray, int, int]:
    """size x size RGB crop centred on the box centre, and its top-left corner in the image."""
    img, b = panel["img"], panel["box"]
    x0, y0 = int(round(b["cx"])) - size // 2, int(round(b["cy"])) - size // 2
    H, W = img.shape[:2]
    if x0 < 0 or y0 < 0 or x0 + size > W or y0 + size > H:
        raise SystemExit(f"Panel {panel['info']['id']}: a {size} px crop centred on the box runs off the image.")
    return cv2.cvtColor(img[y0:y0 + size, x0:x0 + size], cv2.COLOR_BGR2RGB), x0, y0


def show(ax, rgb: np.ndarray) -> None:
    """The crop at its own pixel coordinates (pixel i spans i-0.5 .. i+0.5), enlarged by repetition only."""
    n = rgb.shape[0]
    k = max(1, UPSCALE // n)
    ax.imshow(np.repeat(np.repeat(rgb, k, axis=0), k, axis=1), interpolation="none",
              extent=(-0.5, n - 0.5, n - 0.5, -0.5))
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()


def box_text(b: dict) -> str:
    return f"{round(b['w'])} x {round(b['h'])} px"


def contrasting(rgb: np.ndarray) -> str:
    """Black on a light patch, white on a dark one."""
    luma = float((rgb[..., :3] @ [0.299, 0.587, 0.114]).mean()) if rgb.size else 0
    return INK if luma > 110 else SURFACE


def scale_bar(ax, rgb: np.ndarray, length: int) -> None:
    n = rgb.shape[0]
    x0, y = 0.07 * n, 0.78 * n
    colour = contrasting(rgb[int(y - 0.16 * n):int(y + 0.03 * n), int(x0 - 0.03 * n):int(x0 + length + 0.03 * n)])
    ax.plot([x0 - 0.5, x0 + length - 0.5], [y, y], color=colour, lw=1.2, solid_capstyle="butt")
    ax.text(x0 + length / 2 - 0.5, y - 0.03 * n, f"{length} px", color=colour, ha="center", va="bottom")


def dimension_lines(ax, b: dict, x0: int, y0: int, n: int) -> None:
    """Width below the box and height right of it, each with end ticks, just outside the fly."""
    left, right = b["cx"] - b["w"] / 2 - x0 - 0.5, b["cx"] + b["w"] / 2 - x0 - 0.5
    top, bottom = b["cy"] - b["h"] / 2 - y0 - 0.5, b["cy"] + b["h"] / 2 - y0 - 0.5
    off, tick = 0.06 * n, 0.025 * n
    kw = dict(color=INK, lw=0.6, solid_capstyle="butt")
    y = bottom + off
    ax.plot([left, right], [y, y], **kw)
    for x in (left, right):
        ax.plot([x, x], [y - tick, y + tick], **kw)
    ax.text((left + right) / 2, y + tick + 0.01 * n, f"{round(b['w'])} px", color=INK, ha="center", va="top")
    x = right + off
    ax.plot([x, x], [top, bottom], **kw)
    for yy in (top, bottom):
        ax.plot([x - tick, x + tick], [yy, yy], **kw)
    ax.text(x + tick + 0.015 * n, (top + bottom) / 2, f"{round(b['h'])} px", color=INK, ha="left", va="center")


def title_height_in(fig, lines: int) -> float:
    """Height of a title of this many lines plus its pad, in inches."""
    probe = fig.text(0, 0, "\n".join(["Xg"] * lines))
    h = probe.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi
    probe.remove()
    return h + TITLE_PAD_PT / 72


def plot_visibility(s: dict, save_dir: Path, name: str, labels: str) -> list[Path]:
    """One version of the figure: labels "titles" (condition and box size above each panel) or "letters"
    ((a), (b), ... only, for a caption to name them)."""
    if labels not in ("titles", "letters"):
        raise SystemExit(f"outputs: style must be 'titles' or 'letters', not '{labels}'.")
    panels_cfg = s["panels"]
    if len(panels_cfg) != 8:
        raise SystemExit(f"visibility_figure.panels needs 8 panels (2 x 4), not {len(panels_cfg)}.")
    n, zoom_cfg = s["crop_px"], s["zoom"]
    panels = [load_panel(p, n) for p in panels_cfg]
    by_id = {p["info"]["id"]: p for p in panels}
    if zoom_cfg["panel"] not in by_id:
        raise SystemExit(f"zoom.panel '{zoom_cfg['panel']}' is not one of the panels' ids.")

    pf.setup(s["font_pt"])
    W, g = s["width_in"], s["gap_in"]
    fig = plt.figure(figsize=(W, 2))
    T = title_height_in(fig, 2 if labels == "titles" else 1)
    side = (W - T - 5 * g) / 6            # small panel: 4 sides + 3 gaps + gap + zoom (2 sides + T + g) = W
    zoom_side = 2 * side + T + g          # from the top of row 1 to the bottom of row 2
    margin = 0.02
    H = margin + 2 * T + 2 * side + g + margin
    fig.set_size_inches(W, H)

    def axes(x, y_top, size):             # inches from the top-left corner -> figure fraction
        return fig.add_axes((x / W, (H - y_top - size) / H, size / W, size / H))

    rows = []
    for i, panel in enumerate(panels):
        r, c = divmod(i, 4)
        ax = axes(c * (side + g), margin + T + r * (side + g + T), side)
        rgb, x0, y0 = crop(panel, n)
        show(ax, rgb)
        letter = LETTER.format("abcdefghijklmnopqrstuvwxyz"[i])
        if labels == "titles":
            ax.set_title(f"{panel['info']['condition']}\n{box_text(panel['box'])}", pad=TITLE_PAD_PT, linespacing=1.15)
        else:
            ax.set_title(letter, pad=TITLE_PAD_PT, loc="left")
        if i == 0:
            scale_bar(ax, rgb, s["scale_bar_px"])
        rows.append(dict(panel=f"row {r + 1}, col {c + 1}", letter=letter, **panel["info"], **_box_cols(panel["box"]),
                         crop_x0=x0, crop_y0=y0, crop_px=n))

    z = by_id[zoom_cfg["panel"]]
    zn = zoom_cfg["crop_px"]
    ax = axes(4 * (side + g), margin + T, zoom_side)
    rgb, x0, y0 = crop(z, zn)
    show(ax, rgb)
    dimension_lines(ax, z["box"], x0, y0, zn)
    letter = LETTER.format("abcdefghijklmnopqrstuvwxyz"[len(panels)])
    if labels == "titles":
        ax.set_title(zoom_cfg["title"], pad=TITLE_PAD_PT)
    else:
        ax.set_title(letter, pad=TITLE_PAD_PT, loc="left")
    rows.append(dict(panel="zoom", letter=letter, **{**z["info"], "condition": zoom_cfg["title"]}, **_box_cols(z["box"]),
                     crop_x0=x0, crop_y0=y0, crop_px=zn))

    problems = pf.layout_problems(fig, s["font_pt"])
    for p in problems:
        print(f"LAYOUT PROBLEM: {p}")
    fig.patch.set_facecolor(SURFACE)
    paths = pf.save(fig, save_dir, name, s["dpi"])
    csv_path = save_dir / f"{name}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: small panels: {side:.3f} in for {n} px ({n / side:.0f} px/in); zoom: {zoom_side:.3f} in for {zn} px; "
          f"figure {W:.2f} x {H:.2f} in")
    return paths + [csv_path]


def _box_cols(b: dict) -> dict:
    """The ground-truth box in the pixels of the image the crop is taken from."""
    return dict(box_cx_px=round(b["cx"], 2), box_cy_px=round(b["cy"], 2), box_w_px=round(b["w"], 2),
                box_h_px=round(b["h"], 2), box_label=box_text(b))


def main():
    parser = argparse.ArgumentParser(description="Ground-truth fly crops per visibility condition, with a zoomed panel.")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    args = parser.parse_args()
    config = load_config(args.config)
    s = config.get("visibility_figure")
    if not s:
        raise SystemExit("The config has no 'visibility_figure' section (see configs/figures.visibility.json).")
    save_dir = Path(s["save_dir"]) if s.get("save_dir") else Path(config["output_dir"]) / "evaluation_figures"
    for out in s["outputs"]:
        for path in plot_visibility(s, save_dir, out["name"], out["style"]):
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
