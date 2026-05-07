#!/usr/bin/env python3
"""
Model camera-only inference loop (no robot actuation).

Loads a pretrained policy similarly to lerobot-record (policy + processors),
captures camera frames, runs predict_action, and prints action/timing.
It never calls robot.send_action().
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

MODEL_DEFAULT_POLICY = {
    "pi05": "ArshiaE/pi05_pick_and_place",
    "smolvla": "ArshiaE/smolvla_all_tasks_100_percent_merged-pick-and-place-into-cup",
}

# Model-specific preferred visual feature key order.
MODEL_VISUAL_KEY_ORDER = {
    "pi05": [
        "observation.images.side",
        "observation.images.top",
    ],
    "smolvla": [
        "observation.images.camera1",
        "observation.images.camera2",
        "observation.images.camera3",
    ],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["pi05", "smolvla"], default="pi05")
    p.add_argument("--policy-path", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--camera-a", default="/dev/video2")
    p.add_argument("--camera-b", default="/dev/video0")
    p.add_argument("--camera-c", default="/dev/video0")
    p.add_argument(
        "--num-cameras",
        type=int,
        default=2,
        choices=[1, 2, 3],
        help="How many physical cameras to use for visual inputs; defaults to 2.",
    )
    p.add_argument(
        "--camera-map-json",
        default="",
        help='Optional explicit mapping, e.g. {"observation.images.side":"/dev/video2","observation.images.top":"/dev/video0"}',
    )
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--task", default="Pick and place into cup.")
    p.add_argument("--robot-type", default="so101_follower")
    p.add_argument("--output-jsonl", default="")
    p.add_argument(
        "--results-dir",
        default="",
        help="Optional directory used for auto-generated per-run output files.",
    )
    p.add_argument(
        "--energy-source",
        choices=["auto", "none", "nvidia-smi", "nvidia-estimate", "tegrastats"],
        default="tegrastats",
        help="Power source for energy estimation. Default uses tegrastats.",
    )
    p.add_argument(
        "--gpu-index",
        type=int,
        default=0,
        help="Unused for tegrastats sampling; kept for CLI compatibility.",
    )
    p.add_argument(
        "--energy-sample-every",
        type=int,
        default=1,
        help="Sample power every N steps and reuse last sample between polls.",
    )
    p.add_argument(
        "--power-trace-csv",
        default="",
        help="Optional CSV output path for power over time (for plotting).",
    )
    p.add_argument(
        "--clean-results-dir",
        default="/workspace/model_envs/bin/new_rsults/without_anomolies",
        help="Directory where cleaned outputs (without warmup/anomaly spikes) are saved.",
    )
    p.add_argument(
        "--anomaly-mad-multiplier",
        type=float,
        default=6.0,
        help="Outlier threshold for loop_ms in cleaned outputs: median + multiplier * MAD.",
    )
    p.add_argument(
        "--fallback-power-w",
        type=float,
        default=-1.0,
        help="Optional constant fallback power in watts if telemetry is unavailable (set >= 0 to enable).",
    )
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


class PowerSampler:
    def __init__(self, source: str, gpu_index: int, fallback_power_w: float, log) -> None:
        self.source = source
        self.gpu_index = gpu_index
        self.fallback_power_w = fallback_power_w
        self.log = log
        self.enabled = False
        self.resolved_source = "none"
        self.last_sample_kind = "none"
        self._warned_unavailable_power = False
        self._warned_constant_mode = False
        self._warned_tegrastats_sum_mode = False
        self._setup()

    def _setup(self) -> None:
        source = self.source
        if source == "none":
            return

        if source == "auto":
            if shutil.which("tegrastats"):
                source = "tegrastats"
            else:
                source = "none"

        if source in {"nvidia-smi", "nvidia-estimate"}:
            self.log("    energy: nvidia-smi modes are deprecated in this script; using tegrastats instead.")
            source = "tegrastats"

        if source == "tegrastats":
            if not shutil.which("tegrastats"):
                self.log("    energy: tegrastats not found; disabling energy sampling")
                return
            self.enabled = True
            self.resolved_source = source
            self.log("    energy: enabled source=tegrastats")
            return

        self.log(f"    energy: unsupported source={source}; disabling")

    def _fallback_or_none(self, unavailable_msg: str) -> float | None:
        if self.fallback_power_w >= 0.0:
            if not self._warned_constant_mode:
                self.log(
                    f"    energy: {unavailable_msg}; using constant fallback "
                    f"power={self.fallback_power_w:.1f}W."
                )
                self._warned_constant_mode = True
            self.last_sample_kind = "constant"
            return self.fallback_power_w

        if not self._warned_unavailable_power:
            self.log(unavailable_msg)
            self._warned_unavailable_power = True
        self.last_sample_kind = "none"
        return None

    @staticmethod
    def _parse_tegrastats_rails_mw(line: str) -> dict[str, float]:
        # Handles common Jetson formats:
        # - "VIN_SYS_5V0 3646mW/3646mW"
        # - "VDD_IN 5123/4890" (units implied mW)
        # - "VDD_CPU 1800mW"
        rails: dict[str, float] = {}
        pattern = (
            r"\b([A-Z0-9_]+)\s+"
            r"(\d+(?:\.\d+)?)"
            r"(?:mW)?"
            r"(?:/\d+(?:\.\d+)?(?:mW)?)?"
        )
        for name, first in re.findall(pattern, line):
            try:
                rails[name] = float(first)
            except ValueError:
                continue
        return rails

    def _sample_tegrastats_watts(self) -> float | None:
        proc = subprocess.Popen(
            ["tegrastats", "--interval", "200"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            if proc.stdout is None:
                return self._fallback_or_none(
                    "    energy: tegrastats produced no output; power/energy metrics will stay unavailable."
                )
            last_nonempty_line = ""
            for _ in range(5):
                line = proc.stdout.readline().strip()
                if not line:
                    continue
                last_nonempty_line = line
                rails_mw = self._parse_tegrastats_rails_mw(line)
                if not rails_mw:
                    continue

                preferred_total_rails = ("VIN_SYS_5V0", "VDD_IN", "POM_5V_IN")
                for rail in preferred_total_rails:
                    if rail in rails_mw:
                        self.last_sample_kind = "tegrastats"
                        return rails_mw[rail] / 1000.0

                if not self._warned_tegrastats_sum_mode:
                    self.log(
                        "    energy: tegrastats total rail not found; summing reported rails as approximate board power."
                    )
                    self._warned_tegrastats_sum_mode = True
                self.last_sample_kind = "tegrastats"
                return sum(rails_mw.values()) / 1000.0

            detail = f" Sample line: {last_nonempty_line[:180]}" if last_nonempty_line else ""
            return self._fallback_or_none(
                "    energy: tegrastats output had no parseable power rails; power/energy metrics will stay unavailable."
                + detail
            )
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except Exception:
                proc.kill()

    def sample_watts(self) -> float | None:
        if not self.enabled:
            self.last_sample_kind = "none"
            return None

        if self.resolved_source != "tegrastats":
            return self._fallback_or_none(
                f"    energy: unsupported resolved source={self.resolved_source}; power/energy metrics unavailable"
            )

        try:
            return self._sample_tegrastats_watts()
        except Exception:
            return self._fallback_or_none(
                "    energy: tegrastats query failed; power/energy metrics will stay unavailable"
            )


def force_venv_site_packages() -> None:
    # Ensure imports come from the same interpreter environment as lerobot-record.
    sp = "/opt/venv/lib/python3.12/site-packages"
    if os.path.isdir(sp) and sp not in sys.path:
        sys.path.insert(0, sp)


def open_camera(path: str, width: int, height: int) -> cv2.VideoCapture:
    import cv2

    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera: {path}")
    return cap


def order_visual_keys(model: str, input_visual_keys: list[str]) -> list[str]:
    preferred = MODEL_VISUAL_KEY_ORDER.get(model, [])
    preferred_present = [k for k in preferred if k in input_visual_keys]
    leftovers = sorted([k for k in input_visual_keys if k not in preferred_present])
    return preferred_present + leftovers


def build_visual_map(
    model: str,
    input_visual_keys: list[str],
    camera_a: str,
    camera_b: str,
    camera_c: str,
    num_cameras: int,
    camera_map_json: str,
) -> tuple[dict[str, str], str]:
    # Highest priority: explicit JSON mapping from CLI.
    if camera_map_json:
        parsed = json.loads(camera_map_json)
        if not isinstance(parsed, dict):
            raise ValueError("--camera-map-json must parse to a dict")
        return ({str(k): str(v) for k, v in parsed.items()}, "explicit --camera-map-json")

    ordered_keys = order_visual_keys(model, input_visual_keys)
    if not ordered_keys:
        return ({}, "no visual keys")

    # Physical camera slots. For 2-camera mode we intentionally duplicate B for 3rd+ keys.
    if num_cameras == 1:
        slots = [camera_a, camera_a, camera_a]
    elif num_cameras == 2:
        slots = [camera_a, camera_b, camera_b]
    else:
        slots = [camera_a, camera_b, camera_c]

    mapped: dict[str, str] = {}
    for i, key in enumerate(ordered_keys):
        slot_idx = min(i, len(slots) - 1)
        mapped[key] = slots[slot_idx]

    return (mapped, f"auto model={model} num_cameras={num_cameras}")


def main() -> int:
    args = parse_args()
    force_venv_site_packages()
    log = (lambda msg: None) if args.quiet else (lambda msg: print(msg, flush=True))
    import cv2
    import numpy as np
    import torch

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.utils.control_utils import predict_action
    from lerobot.utils.utils import get_safe_torch_device

    policy_path = args.policy_path or MODEL_DEFAULT_POLICY[args.model]

    log("[1/6] Loading policy config...")
    t0 = time.perf_counter()
    cfg = PreTrainedConfig.from_pretrained(policy_path)
    cfg.device = args.device
    cfg.pretrained_path = policy_path
    log(
        f"    model={args.model} policy_path={policy_path} "
        f"policy.type={cfg.type} device={cfg.device} load_cfg_ms={(time.perf_counter()-t0)*1000:.1f}"
    )

    log("[2/6] Loading pretrained policy weights...")
    t0 = time.perf_counter()
    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(pretrained_name_or_path=policy_path, config=cfg)
    policy.to(cfg.device)
    policy.eval()
    log(f"    loaded policy class={policy_cls.__name__} load_weights_ms={(time.perf_counter()-t0)*1000:.1f}")

    log("[3/6] Building preprocess/postprocess pipelines...")
    t0 = time.perf_counter()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=cfg.pretrained_path,
        preprocessor_overrides={"device_processor": {"device": cfg.device}},
    )
    log(f"    processors ready in {(time.perf_counter()-t0)*1000:.1f} ms")

    state_feature = cfg.input_features.get("observation.state")
    state_dim = state_feature.shape[0] if state_feature is not None else 6

    visual_keys = [k for k in cfg.input_features.keys() if k.startswith("observation.images.")]
    visual_map, mapping_source = build_visual_map(
        model=args.model,
        input_visual_keys=visual_keys,
        camera_a=args.camera_a,
        camera_b=args.camera_b,
        camera_c=args.camera_c,
        num_cameras=args.num_cameras,
        camera_map_json=args.camera_map_json,
    )
    if not visual_map:
        raise RuntimeError("No visual input features found in policy config.")

    missing = [k for k in visual_keys if k not in visual_map]
    if missing:
        raise RuntimeError(
            f"Camera mapping does not cover all visual keys. Missing: {missing}. "
            "Pass --camera-map-json explicitly."
        )

    # Open each unique camera path once, then fan out frame to mapped feature keys.
    unique_cam_paths = sorted(set(visual_map.values()))

    log("[4/6] Opening cameras...")
    t0 = time.perf_counter()
    caps = {path: open_camera(path, args.width, args.height) for path in unique_cam_paths}
    log(
        "    cameras open mapping="
        f"{visual_map} source={mapping_source} {args.width}x{args.height} open_ms={(time.perf_counter()-t0)*1000:.1f}"
    )

    out_fp = None
    trace_fp = None
    output_jsonl_path = args.output_jsonl
    power_trace_csv_path = args.power_trace_csv
    if not output_jsonl_path and not power_trace_csv_path:
        ts = time.strftime("%Y%m%d_%H%M%S")
        default_dir = Path(args.results_dir) if args.results_dir else Path("/workspace/model_envs/bin/results")
        base = f"{args.model}_{ts}"
        output_jsonl_path = str(default_dir / f"{base}.jsonl")
        power_trace_csv_path = str(default_dir / f"{base}_power.csv")
        log(f"    auto outputs enabled: jsonl={output_jsonl_path} csv={power_trace_csv_path}")

    if output_jsonl_path:
        out_path = Path(output_jsonl_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_fp = out_path.open("a", encoding="utf-8")
        log(f"[5/6] Writing inference records to {out_path}")
    else:
        log("[5/6] No JSONL output file requested")

    if power_trace_csv_path:
        trace_path = Path(power_trace_csv_path)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        is_empty = (not trace_path.exists()) or (trace_path.stat().st_size == 0)
        trace_fp = trace_path.open("a", encoding="utf-8")
        if is_empty:
            trace_fp.write(
                "unix_ts,rel_t_s,step,phase,capture_ms,infer_ms,loop_ms,power_w,power_kind,step_energy_j,cumulative_energy_j\n"
            )
            trace_fp.flush()
        log(f"    power trace CSV enabled: {trace_path}")

    target_dt = 1.0 / max(args.fps, 1e-6)
    sampler = PowerSampler(args.energy_source, args.gpu_index, args.fallback_power_w, log)
    energy_sample_every = max(1, args.energy_sample_every)
    log(
        f"[6/6] Starting inference loop: steps={args.steps} warmup_steps={args.warmup_steps} "
        f"target_fps={args.fps:.2f}"
    )

    infer_ms_values: list[float] = []
    capture_ms_values: list[float] = []
    loop_ms_values: list[float] = []
    power_w_values: list[float] = []
    sample_kind_values: list[str] = []
    energy_j_values: list[float] = []
    trace_rows: list[dict[str, object]] = []
    last_power_w: float | None = None
    cumulative_energy_j = 0.0
    energy_sample_attempts = 0
    run_t0 = time.time()

    try:
        for i in range(args.steps):
            loop_t0 = time.perf_counter()

            cap_t0 = time.perf_counter()
            frames_rgb: dict[str, np.ndarray] = {}
            for cam_path, cap in caps.items():
                ok, frame_bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Failed to read camera frame: {cam_path}")
                frames_rgb[cam_path] = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            capture_ms = (time.perf_counter() - cap_t0) * 1000.0

            obs: dict[str, np.ndarray] = {
                feature_key: frames_rgb[cam_path] for feature_key, cam_path in visual_map.items()
            }
            if "observation.state" in cfg.input_features:
                obs["observation.state"] = np.zeros((state_dim,), dtype=np.float32)

            infer_t0 = time.perf_counter()
            action = predict_action(
                observation=obs,
                policy=policy,
                device=get_safe_torch_device(cfg.device),
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                use_amp=cfg.use_amp,
                task=args.task,
                robot_type=args.robot_type,
            )
            infer_ms = (time.perf_counter() - infer_t0) * 1000.0
            loop_ms = (time.perf_counter() - loop_t0) * 1000.0

            if i % energy_sample_every == 0:
                energy_sample_attempts += 1
                sampled_power = sampler.sample_watts()
                if sampled_power is not None:
                    last_power_w = sampled_power
                    power_w_values.append(sampled_power)
                    sample_kind_values.append(sampler.last_sample_kind)

            step_energy_j = (last_power_w * (loop_ms / 1000.0)) if last_power_w is not None else None
            if step_energy_j is not None:
                cumulative_energy_j += step_energy_j
                energy_j_values.append(step_energy_j)

            infer_ms_values.append(infer_ms)
            capture_ms_values.append(capture_ms)
            loop_ms_values.append(loop_ms)

            # Handle both dict-like and tensor actions.
            action_serializable: dict[str, float]
            if isinstance(action, dict):
                keys = list(action.keys())
                action_serializable = {k: float(action[k]) for k in keys}
                preview = {k: action_serializable[k] for k in keys[:3]}
            elif torch.is_tensor(action):
                flat = action.detach().float().reshape(-1).cpu().tolist()
                action_serializable = {f"action_{j}": float(v) for j, v in enumerate(flat)}
                preview = {k: action_serializable[k] for k in list(action_serializable.keys())[:3]}
                keys = list(action_serializable.keys())
            else:
                # Fallback for unexpected action types.
                action_serializable = {"repr": float("nan")}
                preview = {"repr": 0.0}
                keys = ["repr"]

            phase = "warmup" if i < args.warmup_steps else "run"
            log(
                f"step={i:04d} phase={phase} capture_ms={capture_ms:.1f} "
                f"infer_ms={infer_ms:.1f} loop_ms={loop_ms:.1f} "
                f"power_w={(f'{last_power_w:.1f}' if last_power_w is not None else 'na')} "
                f"power_kind={sampler.last_sample_kind} "
                f"energy_j={(f'{step_energy_j:.3f}' if step_energy_j is not None else 'na')} "
                f"keys={len(keys)} preview={preview}"
            )

            if out_fp is not None:
                row = {
                    "t": time.time(),
                    "step": i,
                    "phase": phase,
                    "capture_ms": capture_ms,
                    "infer_ms": infer_ms,
                    "loop_ms": loop_ms,
                    "power_w": last_power_w,
                    "power_kind": sampler.last_sample_kind,
                    "step_energy_j": step_energy_j,
                    "cumulative_energy_j": cumulative_energy_j,
                    "action": action_serializable,
                }
                out_fp.write(json.dumps(row) + "\n")
                out_fp.flush()

            ts = time.time()
            rel_t_s = ts - run_t0
            trace_row = {
                "unix_ts": ts,
                "rel_t_s": rel_t_s,
                "step": i,
                "phase": phase,
                "capture_ms": capture_ms,
                "infer_ms": infer_ms,
                "loop_ms": loop_ms,
                "power_w": last_power_w,
                "power_kind": sampler.last_sample_kind,
                "step_energy_j": step_energy_j,
                "cumulative_energy_j": cumulative_energy_j,
            }
            trace_rows.append(trace_row)

            if trace_fp is not None:
                trace_fp.write(
                    f"{ts:.6f},{rel_t_s:.6f},{i},{phase},{capture_ms:.3f},{infer_ms:.3f},{loop_ms:.3f},"
                    f"{'' if last_power_w is None else f'{last_power_w:.3f}'},{sampler.last_sample_kind},"
                    f"{'' if step_energy_j is None else f'{step_energy_j:.6f}'},{cumulative_energy_j:.6f}\n"
                )
                trace_fp.flush()

            dt = time.perf_counter() - loop_t0
            sleep_s = target_dt - dt
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        for cap in caps.values():
            cap.release()
        if out_fp is not None:
            out_fp.close()
        if trace_fp is not None:
            trace_fp.close()

    if infer_ms_values:

        def avg(xs: list[float]) -> float:
            return sum(xs) / len(xs)

        run_start = min(args.warmup_steps, len(infer_ms_values))
        run_infer = infer_ms_values[run_start:] or infer_ms_values
        run_cap = capture_ms_values[run_start:] or capture_ms_values
        run_loop = loop_ms_values[run_start:] or loop_ms_values
        run_power = power_w_values[run_start:] or power_w_values
        run_kinds = sample_kind_values[run_start:] or sample_kind_values
        run_energy = energy_j_values[run_start:] or energy_j_values
        total_energy_j = sum(run_energy)
        avg_energy_j_per_step = avg(run_energy) if run_energy else float("nan")
        measured_samples = sum(1 for kind in run_kinds if kind == "measured")
        estimated_samples = sum(1 for kind in run_kinds if kind == "estimated")
        tegrastats_samples = sum(1 for kind in run_kinds if kind == "tegrastats")
        constant_samples = sum(1 for kind in run_kinds if kind == "constant")

        log(
            "summary: "
            f"avg_capture_ms={avg(run_cap):.1f} "
            f"avg_infer_ms={avg(run_infer):.1f} "
            f"avg_loop_ms={avg(run_loop):.1f} "
            f"effective_fps={1000.0/max(avg(run_loop),1e-6):.2f} "
            f"avg_power_w={(f'{avg(run_power):.1f}' if run_power else 'na')} "
            f"power_samples_measured={measured_samples} "
            f"power_samples_estimated={estimated_samples} "
            f"power_samples_tegrastats={tegrastats_samples} "
            f"power_samples_constant={constant_samples} "
            f"avg_energy_j_per_step={(f'{avg_energy_j_per_step:.3f}' if run_energy else 'na')} "
            f"total_energy_j={total_energy_j:.2f} "
            f"total_energy_wh={total_energy_j/3600.0:.4f}"
        )

        if sampler.enabled and energy_sample_attempts > 0 and not power_w_values:
            log(
                "summary: energy sampling was enabled but no valid power values were collected. "
                "Try --energy-source tegrastats or set --fallback-power-w <watts>."
            )

    # Save cleaned traces (without warmup and with loop-time anomaly filtering).
    if trace_rows:
        run_only_rows = [row for row in trace_rows if row["phase"] == "run"]
        loop_ms_run = [float(row["loop_ms"]) for row in run_only_rows]
        kept_rows = run_only_rows
        removed_count = 0
        if loop_ms_run:
            median_loop = statistics.median(loop_ms_run)
            mad_loop = statistics.median([abs(v - median_loop) for v in loop_ms_run])
            if mad_loop > 0:
                threshold = median_loop + args.anomaly_mad_multiplier * mad_loop
                kept_rows = [row for row in run_only_rows if float(row["loop_ms"]) <= threshold]
                removed_count = len(run_only_rows) - len(kept_rows)

        cleaned_rows: list[dict[str, object]] = []
        cleaned_cumulative_energy_j = 0.0
        for row in kept_rows:
            loop_s = float(row["loop_ms"]) / 1000.0
            power_w = row["power_w"]
            clean_step_energy_j = (float(power_w) * loop_s) if power_w is not None else None
            if clean_step_energy_j is not None:
                cleaned_cumulative_energy_j += clean_step_energy_j
            clean_row = dict(row)
            clean_row["step_energy_j"] = clean_step_energy_j
            clean_row["cumulative_energy_j"] = cleaned_cumulative_energy_j
            cleaned_rows.append(clean_row)

        clean_dir = Path(args.clean_results_dir)
        clean_dir.mkdir(parents=True, exist_ok=True)

        if power_trace_csv_path:
            power_name = Path(power_trace_csv_path).name
        else:
            power_name = f"{args.model}_{time.strftime('%Y%m%d_%H%M%S')}_power.csv"
        clean_csv_path = clean_dir / power_name
        with clean_csv_path.open("w", encoding="utf-8") as clean_fp:
            clean_fp.write(
                "unix_ts,rel_t_s,step,phase,capture_ms,infer_ms,loop_ms,power_w,power_kind,step_energy_j,cumulative_energy_j\n"
            )
            for row in cleaned_rows:
                power_w_str = "" if row["power_w"] is None else f"{float(row['power_w']):.3f}"
                step_energy_str = (
                    "" if row["step_energy_j"] is None else f"{float(row['step_energy_j']):.6f}"
                )
                clean_fp.write(
                    f"{float(row['unix_ts']):.6f},{float(row['rel_t_s']):.6f},{int(row['step'])},{row['phase']},"
                    f"{float(row['capture_ms']):.3f},{float(row['infer_ms']):.3f},{float(row['loop_ms']):.3f},"
                    f"{power_w_str},{row['power_kind']},{step_energy_str},"
                    f"{float(row['cumulative_energy_j']):.6f}\n"
                )

        if output_jsonl_path:
            clean_jsonl_path = clean_dir / Path(output_jsonl_path).name
            with clean_jsonl_path.open("w", encoding="utf-8") as clean_json_fp:
                for row in cleaned_rows:
                    clean_json_fp.write(json.dumps(row) + "\n")
            log(
                "cleaned outputs: "
                f"csv={clean_csv_path} jsonl={clean_jsonl_path} "
                f"(run_rows={len(run_only_rows)} kept={len(cleaned_rows)} removed_anomalies={removed_count})"
            )
        else:
            log(
                "cleaned outputs: "
                f"csv={clean_csv_path} "
                f"(run_rows={len(run_only_rows)} kept={len(cleaned_rows)} removed_anomalies={removed_count})"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
