"""Controlled inference-speed benchmark for detectors that were already evaluated.

The FPS in an evaluation run's summary.txt is measured over the whole test set while the
machine may have been busy (training, other evaluations). This re-times the same detectors,
with the exact settings their evaluation run saved, under controlled conditions:

    - the same N test frames for every model, spread evenly over all inputs, decoded into
      RAM first, so disk reads and decoding are never timed;
    - models run one at a time, each loaded, warmed up, timed, then unloaded;
    - only detector.predict() is timed (SAHI slicing + forward passes + merging), as in
      evaluate_models.run_inference, so the numbers compare with the evaluation summaries;
    - before each model the GPU is checked for other processes and its utilisation sampled,
      and the CPU load average is recorded (SAHI slicing and merging run on the CPU).

Each model is given as (evaluation run folder, model name). Its settings come from the
prediction_params.json that the run saved for that model, so weights, slicing, batch size and
thresholds are exactly what produced the reported AP.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import statistics as st
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

from common.datasets import discover_batch, iter_frame_images, load_dataset

from .detectors import build_detector
from .evaluate_models import environment_info
from .predictions import PARAMS_FILE


# ----------------------------------------------------------------------------- model + frames

def saved_model(run_dir: Path, model: str) -> tuple[dict, dict]:
    """(model config, original pooled timing) of `model` in an evaluation run folder."""
    params = sorted(run_dir.glob(f"*/{model}/{PARAMS_FILE}")) or sorted(run_dir.glob(f"{model}/{PARAMS_FILE}"))
    if not params:
        raise SystemExit(f"No {PARAMS_FILE} for model '{model}' in {run_dir}")
    cfg, frames, secs, sources = None, 0, 0.0, set()
    for p in params:
        d = json.loads(p.read_text())
        cfg = cfg or d["model_config"]
        sources.add(d.get("prediction_source"))
        t = d.get("timing") or {}
        frames += t.get("frames", 0)
        secs += t.get("inference_seconds", 0.0)
    timing = {"frames": frames, "inference_seconds": round(secs, 2),
              "fps": round(frames / secs, 2) if secs else None,
              "from_inference": sources == {"inference"}}
    return dict(cfg), timing


def sample_frames(run_dir: Path, n: int) -> tuple[list, list[np.ndarray], str]:
    """n frames spread evenly over all inputs of the run's dataset, decoded to RGB arrays."""
    ds_cfg = json.loads((run_dir / "config.json").read_text())["dataset"]
    pairs = discover_batch(ds_cfg)[0] if ds_cfg.get("type") == "batch" else [ds_cfg]
    frames = [f for pair in pairs for f in load_dataset(pair).frames]
    if n > len(frames):
        raise SystemExit(f"Asked for {n} frames but the dataset has {len(frames)}")
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    chosen = [frames[i] for i in idx]
    images = [img for _, img in tqdm(iter_frame_images(chosen), total=n, desc="Decoding frames",
                                     unit="frame", dynamic_ncols=True)]
    return chosen, images, ds_cfg.get("name", run_dir.name)


# ----------------------------------------------------------------------------- machine state

def _smi(args: list[str]) -> list[list[str]]:
    try:
        out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def smi_bus_id(device: str) -> str | None:
    """nvidia-smi's PCI bus id of a torch device ("cuda:0"). CUDA and nvidia-smi can number GPUs
    differently, so the GPU is matched by bus id rather than by index."""
    try:
        import torch
        i = torch.device(device).index or 0
        prop = torch.cuda.get_device_properties(i)
    except Exception:
        return None
    for r in _smi(["--query-gpu=pci.bus_id"]):
        parts = r[0].split(":")
        if len(parts) == 3 and int(parts[0], 16) == prop.pci_domain_id and int(parts[1], 16) == prop.pci_bus_id:
            return r[0]
    return None


def machine_state(bus_id: str | None, settle: float = 3.0, samples: int = 8, interval: float = 0.4) -> dict:
    """On the benchmark GPU: other compute processes and sampled utilisation / memory.
    Plus the CPU load average (SAHI slicing and merging run on the CPU). Waits `settle` seconds
    first, since nvidia-smi's utilisation still shows the previous model's work for a moment."""
    time.sleep(settle)
    me = os.getpid()
    others = [{"pid": int(r[0]), "name": r[1], "used_mib": r[2]}
              for r in _smi(["--query-compute-apps=pid,process_name,used_memory,gpu_bus_id"])
              if len(r) >= 4 and r[0].isdigit() and int(r[0]) != me and (bus_id is None or r[3] == bus_id)]
    gpu_args = ["--query-gpu=utilization.gpu,memory.used"] + ([f"--id={bus_id}"] if bus_id else [])
    util, mem = [], []
    for _ in range(samples):
        for r in _smi(gpu_args)[:1]:
            util.append(float(r[0]))
            mem.append(float(r[1]))
        time.sleep(interval)
    return {"gpu_bus_id": bus_id,
            "other_gpu_processes": others,
            "gpu_util_pct_median": st.median(util) if util else None,
            "gpu_util_pct_max": max(util) if util else None,
            "gpu_mem_used_mib": max(mem) if mem else None,
            "cpu_loadavg_1m": round(os.getloadavg()[0], 2),
            "cpu_count": os.cpu_count()}


def state_warnings(s: dict, util_limit: float) -> list[str]:
    w = []
    if s["other_gpu_processes"]:
        w.append("other GPU processes: " + ", ".join(f"{p['name']} (pid {p['pid']}, {p['used_mib']} MiB)"
                                                     for p in s["other_gpu_processes"]))
    if s["gpu_util_pct_median"] is not None and s["gpu_util_pct_median"] > util_limit:
        w.append(f"GPU utilisation {s['gpu_util_pct_median']:.0f}% (median of samples) before loading "
                 f"(limit {util_limit:.0f}%)")
    if s["cpu_loadavg_1m"] > 0.5 * (s["cpu_count"] or 1):
        w.append(f"CPU load average {s['cpu_loadavg_1m']} on {s['cpu_count']} cores")
    return w


def unload(det) -> None:
    """Free the model: stop an mmdet worker process, release CUDA memory."""
    worker = getattr(getattr(det, "model", None), "worker", None)
    if worker is not None:
        worker.close()
    det.model = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ----------------------------------------------------------------------------- benchmark

def time_model(cfg: dict, images: list[np.ndarray], warmup: int) -> tuple[list[float], float]:
    det = build_detector(cfg)
    t0 = time.perf_counter()
    det.ensure_loaded()
    load_s = time.perf_counter() - t0
    try:
        for img in images[:warmup]:
            det.predict(img)
        ms = []
        for img in tqdm(images, desc=f"Timing [{det.name}]", unit="frame", leave=False, dynamic_ncols=True):
            t = time.perf_counter()
            det.predict(img)   # returns numpy, so GPU work has finished when it returns
            ms.append(1000 * (time.perf_counter() - t))
    finally:
        unload(det)
    return ms, load_s


def summarise(ms: list[float]) -> dict:
    q = np.percentile(ms, [5, 95])
    mean = st.fmean(ms)
    return {"frames": len(ms), "ms_mean": round(mean, 2), "ms_median": round(st.median(ms), 2),
            "ms_p5": round(float(q[0]), 2), "ms_p95": round(float(q[1]), 2),
            "fps": round(1000 / mean, 2)}


def run_benchmark(models: list[tuple[str, str]], output_root: Path, n_frames: int = 200, warmup: int = 20,
                  rounds: int = 2, util_limit: float = 50.0, strict: bool = False,
                  run_name: str | None = None, save_root: Path | None = None,
                  device: str | None = None) -> Path:
    """models: (evaluation run folder name under output_root, model name) pairs. Results go to
    save_root (default output_root) / run_name. device: run every model on this device (e.g.
    "cuda:1") instead of the one its evaluation used; it changes speed only, not predictions.
    rounds > 1 repeats the whole set, reversing the order each round, so drift in machine
    load shows up as a difference between rounds instead of favouring one model."""
    if warmup > n_frames:
        raise SystemExit("warmup can't exceed n_frames (warm-up frames are taken from the timed set)")
    specs = []
    for run, model in models:
        cfg, orig = saved_model(output_root / run, model)
        if device:
            cfg["device"] = device
        specs.append({"run": run, "model": model, "cfg": cfg, "original": orig})

    frames, images, ds_name = sample_frames(output_root / models[0][0], n_frames)
    out_dir = (save_root or output_root) / (run_name or f"speed_benchmark_{datetime.now():%Y%m%d-%H%M%S}")
    out_dir.mkdir(parents=True, exist_ok=False)

    meta = {"started": datetime.now().isoformat(timespec="seconds"), "environment": environment_info(),
            "dataset": ds_name, "n_frames": n_frames, "warmup": warmup, "rounds": rounds,
            "device_override": device, "frames": [f.key for f in frames], "models": {}}
    per_frame = {s["model"]: [] for s in specs}
    flagged = []

    for r in range(rounds):
        order = specs if r % 2 == 0 else specs[::-1]
        for s in order:
            state = machine_state(smi_bus_id(s["cfg"].get("device", "cuda:0")))
            warns = state_warnings(state, util_limit)
            print(f"\n[round {r + 1}/{rounds}] {s['model']}  (from {s['run']}, "
                  f"{s['cfg'].get('device', 'cuda:0')} = GPU {state['gpu_bus_id']})")
            for w in warns:
                print(f"  WARNING: {w}")
            if warns:
                flagged.append(f"round {r + 1} {s['model']}: " + "; ".join(warns))
                if strict:
                    raise SystemExit("Machine not idle (--strict). Stop the other work and rerun.")
            ms, load_s = time_model(s["cfg"], images, warmup)
            res = summarise(ms)
            print(f"  {res['ms_mean']:.1f} ms/frame mean, {res['ms_median']:.1f} median "
                  f"(p5 {res['ms_p5']:.1f}, p95 {res['ms_p95']:.1f}) -> {res['fps']:.2f} FPS")
            per_frame[s["model"]].extend(ms)
            m = meta["models"].setdefault(s["model"], {"run": s["run"], "model_config": s["cfg"],
                                                        "original_eval_timing": s["original"], "rounds": []})
            m["rounds"].append({"round": r + 1, "state_before": state, "warnings": warns,
                                "load_seconds": round(load_s, 1), **res, "ms_per_frame": [round(x, 2) for x in ms]})

    rows = []
    for s in specs:
        m = meta["models"][s["model"]]
        m["overall"] = summarise(per_frame[s["model"]])
        rnd = [x["fps"] for x in m["rounds"]]
        rows.append({"model": s["model"], "run": s["run"], **m["overall"],
                     "fps_by_round": " / ".join(f"{x:.2f}" for x in rnd),
                     "round_spread_pct": round(100 * (max(rnd) - min(rnd)) / st.fmean(rnd), 1),
                     "original_eval_fps": s["original"]["fps"]})
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    meta["warnings"] = flagged

    (out_dir / "benchmark.json").write_text(json.dumps(meta, indent=2, default=str))
    with open(out_dir / "benchmark.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = format_summary(meta, rows)
    (out_dir / "summary.txt").write_text(summary)
    print("\n" + summary)
    print(f"Saved to {out_dir.resolve()}")
    return out_dir


def format_summary(meta: dict, rows: list[dict]) -> str:
    env = meta["environment"]
    lines = [
        f"Inference speed benchmark  ({meta['started']} -> {meta['finished']})",
        f"  GPU {env.get('gpu')}, torch {env.get('torch')}, sahi {env.get('sahi')}",
        f"  {meta['n_frames']} frames from '{meta['dataset']}' (evenly spaced, decoded to RAM first), "
        f"{meta['warmup']} warm-up frames, {meta['rounds']} round(s), order reversed each round",
        f"  device: {meta['device_override'] or 'as in each evaluation run'}",
        "  timed: detector.predict() only = SAHI slicing + forward passes + merging (as in the evaluation runs)",
        "",
        f"  {'model':<34} {'ms/frame':>9} {'median':>8} {'p5':>7} {'p95':>7} {'FPS':>6}  "
        f"{'FPS by round':<14} {'spread':>6}  {'eval FPS':>8}",
    ]
    for r in rows:
        lines.append(f"  {r['model']:<34} {r['ms_mean']:>9.1f} {r['ms_median']:>8.1f} {r['ms_p5']:>7.1f} "
                     f"{r['ms_p95']:>7.1f} {r['fps']:>6.2f}  {r['fps_by_round']:<14} {r['round_spread_pct']:>5.1f}%  "
                     f"{r['original_eval_fps'] if r['original_eval_fps'] is not None else '-':>8}")
    lines += ["", "  eval FPS: from the evaluation run the model came from (full test set, uncontrolled conditions)."]
    if meta["warnings"]:
        lines += ["", "  WARNINGS (machine was not idle before these models; their numbers may be inflated):"]
        lines += [f"    {w}" for w in meta["warnings"]]
    else:
        lines += ["", "  No other GPU processes or high load were seen before any model."]
    return "\n".join(lines) + "\n"
