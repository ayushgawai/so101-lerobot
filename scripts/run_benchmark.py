"""Paired ACT vs SmolVLA benchmark runner, driven by ACT_SmolVLA_160_trial_benchmark.xlsx.

One session = one condition tab. Both policies stay loaded on one robot connection, so each
layout is run with both models back to back, in the order the workbook presets (ACT first on
odd layouts, SmolVLA first on even). For every run the script:

  1. speaks the setup (new layout for the first model, restore it for the second),
  2. waits for you at the prompt before the trial starts,
  3. runs the policy with no time limit; autonomous retries stay inside the same run, and you
     tap Up arrow for every grasp attempt (Down arrow undoes one),
  4. returns the arm home, saves the episode and asks you to score the whole run,
  5. writes the score and grasp attempts into the workbook and appends it to a CSV log.

The workbook is the source of truth for progress: re-running the same condition continues at
the first unscored row. An invalid run gets a repeat row appended below the table (as the
Instructions tab requires) and is re-run straight away.

--max-attempts N is the common stopping rule: tapping attempt N+1 ends the trial (the extra tap
is not counted). Use the same value for both models and every condition; 0 = no limit.

--smolvla-inference rtc runs SmolVLA with Real-Time Chunking: the next chunk is computed on a
background thread while the current one plays, instead of the arm pausing ~0.3 s per chunk.
ACT has no RTC support and always runs sync (its per-chunk pause is ~13 ms). The mode is
written to the CSV log for every run.

Keys during a trial: Up = grasp attempt +1 | Down = undo | Right = end trial |
Left = discard and redo | Esc = stop session.
Usually launched through scripts/run_eval.ps1.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import logging
import subprocess
import sys
import threading
import time
from copy import copy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Event

import torch
from openpyxl import load_workbook

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.configs import PreTrainedConfig
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.datasets import VideoEncodingManager
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.robots.so_follower import SO101FollowerConfig
from lerobot.rollout.configs import EpisodicStrategyConfig, RolloutConfig
from lerobot.rollout.context import HardwareContext, RolloutContext, build_rollout_context
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.rollout.inference import RTCInferenceConfig, RTCInferenceEngine, SyncInferenceConfig
from lerobot.rollout.strategies.episodic import CAMERA_WINDOW, EpisodicStrategy
from lerobot.utils.constants import HF_LEROBOT_HOME, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.keyboard_input import init_keyboard_listener
from lerobot.utils.utils import init_logging

from make_paired_benchmark import CONDITIONS, outcome_formula

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = REPO_ROOT / "ACT_SmolVLA_160_trial_benchmark.xlsx"
MODELS = ("ACT", "SmolVLA")
FIRST_ROW = 5  # rows 1-4 are title, subtitle, blank, header
COL_GRASPED, COL_PLACED, COL_FAILURE, COL_NOTES, COL_CHECK, COL_ATTEMPTS = 4, 5, 6, 7, 8, 9

# Spoken setup per condition (index = condition number - 1), for the first model of a layout.
SETUP = [
    "Bowl on its mark. Cube on its mark. You may turn the cube on the table.",
    "Bowl on its mark. Put the cube somewhere new in the reachable area.",
    "Move the bowl somewhere new. Cube on its mark.",
    "Move the bowl and the cube somewhere new.",
]
# Failure modes in workbook spelling; which are allowed depends on Grasped (see Instructions tab).
FAIL_NO_GRASP = ["no-grasp", "safety-stop / other"]
FAIL_GRASPED = ["grasped-dropped", "wrong-placement", "safety-stop / other"]
# How a run that did not succeed ended ("Trial endpoint / retries": record the reason).
END_REASONS = {
    "t": "manual termination (stall / no further progress)",
    "s": "safety intervention",
    "a": "human assistance",
    "l": "attempt limit reached",
}


def flush_console() -> None:
    """Drop keys typed during a trial (arrow presses land in the console buffer and would
    otherwise pre-fill or recall history at the next prompt)."""
    with contextlib.suppress(ImportError):
        import msvcrt

        while msvcrt.kbhit():
            msvcrt.getwch()


# --------------------------------------------------------------------------- voice


class Voice:
    """Windows SAPI voice in one long-lived PowerShell process.

    lerobot's ``say()`` starts a new PowerShell per phrase and kills it after 5 s, which cuts
    off long setup instructions. Here each line written to stdin is spoken in order and
    acknowledged on stdout, so ``say(wait=True)`` returns when the phrase has finished.
    ``say(wait=False)`` is safe from the key-listener thread.
    """

    _PS = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = {rate}; "
        "while ($null -ne ($l = [Console]::In.ReadLine())) {{ $s.Speak($l); [Console]::Out.WriteLine('ok') }}"
    )

    def __init__(self, enabled: bool, rate: int = 1):
        self._proc = None
        self._pending = 0
        self._lock = threading.Lock()
        if not enabled:
            return
        try:
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", self._PS.format(rate=rate)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as e:
            logging.warning("Voice disabled: %s", e)

    def say(self, text: str, wait: bool = True) -> None:
        print(f"  >> {text}")
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return
            try:
                self._proc.stdin.write(text.replace("\n", " ") + "\n")
                self._pending += 1
            except OSError:
                self._proc = None
                return
        if wait:
            self.wait()

    def wait(self) -> None:
        """Block until everything queued so far has been spoken (main thread only)."""
        while True:
            with self._lock:
                if not self._pending or self._proc is None:
                    return
            self._proc.stdout.readline()
            with self._lock:
                self._pending -= 1

    def close(self) -> None:
        if self._proc is not None:
            self.wait()
            self._proc.stdin.close()
            self._proc.wait(timeout=5)


# --------------------------------------------------------------------------- attempt counter


class AttemptCounter:
    """Live grasp-attempt tally: Up arrow = +1, Down arrow = undo, only while a trial runs.

    With ``max_attempts`` > 0, the tap that would exceed it ends the trial instead of counting.
    """

    def __init__(self, voice: Voice, events: dict, max_attempts: int):
        from pynput import keyboard

        self._key = keyboard.Key
        self.voice, self.events, self.max_attempts = voice, events, max_attempts
        self.count, self.limit_hit, self.active = 0, False, False
        self._listener = keyboard.Listener(on_press=self._on_press)
        self._listener.start()

    def start(self) -> None:
        self.count, self.limit_hit, self.active = 0, False, True

    def stop(self) -> None:
        self.active = False

    def _on_press(self, key) -> None:
        if not self.active:
            return
        if key == self._key.up:
            if self.max_attempts and self.count >= self.max_attempts:
                self.limit_hit = True
                self.events["exit_early"] = True
                self.voice.say(f"Attempt limit of {self.max_attempts} reached. Ending the trial.", wait=False)
                return
            self.count += 1
            final = " Final attempt." if self.max_attempts and self.count == self.max_attempts else ""
            self.voice.say(f"Attempt {self.count}.{final}", wait=False)
        elif key == self._key.down and self.count > 0:
            self.count -= 1
            self.voice.say(f"Undo. {self.count} attempts.", wait=False)

    def close(self) -> None:
        self._listener.stop()


# --------------------------------------------------------------------------- workbook


@dataclass
class Run:
    row: int
    run: int
    layout: str
    model: str
    scored: bool
    valid: bool  # scored and not invalid-run


@dataclass
class Score:
    grasped: str = ""
    placed: str = ""
    failure: str = ""
    notes: str = ""
    attempts: int | None = None
    end_reason: str = ""

    @property
    def success(self) -> bool:
        return self.grasped == "Y" and self.placed == "Y"


class Scoresheet:
    """Reads the run plan from one condition tab and writes scores back to it."""

    def __init__(self, path: Path, condition: int, voice: Voice):
        self.path = path
        self.sheet = CONDITIONS[condition - 1][0]
        self.voice = voice

    def runs(self) -> list[Run]:
        ws = load_workbook(self.path)[self.sheet]
        out = []
        for r in range(FIRST_ROW, ws.max_row + 1):
            run, layout, model = (ws.cell(r, c).value for c in (1, 2, 3))
            if run is None or model not in MODELS:
                continue
            inputs = [ws.cell(r, c).value for c in (COL_GRASPED, COL_PLACED, COL_FAILURE, COL_ATTEMPTS)]
            scored = any(v not in (None, "") for v in inputs)
            out.append(Run(r, int(run), layout, model, scored, scored and inputs[2] != "invalid-run"))
        return out

    def _save(self, wb) -> bool:
        while True:
            try:
                wb.save(self.path)
                return True
            except PermissionError:
                self.voice.say("The workbook is locked. Close it in Excel.")
                if ask("Workbook is open in Excel. Close it, then [Enter] retry / s skip (CSV log only)", "rs", "r") == "s":
                    return False

    def write(self, run: Run, score: Score) -> bool:
        wb = load_workbook(self.path)
        ws = wb[self.sheet]
        values = {
            COL_GRASPED: score.grasped,
            COL_PLACED: score.placed,
            COL_FAILURE: score.failure,
            COL_NOTES: score.notes,
            COL_ATTEMPTS: score.attempts,
        }
        for col, value in values.items():
            ws.cell(run.row, col, None if value in ("", None) else value)
        return self._save(wb)

    def add_repeat(self, run: Run) -> Run | None:
        """Append a repeat row for an invalid run: same layout/model, next run number."""
        wb = load_workbook(self.path)
        ws = wb[self.sheet]
        rows = [r for r in range(FIRST_ROW, ws.max_row + 1) if ws.cell(r, 1).value is not None]
        new_row = rows[-1] + 1
        new_run = max(int(ws.cell(r, 1).value) for r in rows) + 1
        for col in range(1, COL_ATTEMPTS + 1):
            ws.cell(new_row, col)._style = copy(ws.cell(run.row, col)._style)
        ws.row_dimensions[new_row].height = ws.row_dimensions[run.row].height
        for col, value in ((1, new_run), (2, run.layout), (3, run.model), (COL_CHECK, outcome_formula(new_row))):
            ws.cell(new_row, col, value)
        if not self._save(wb):
            return None
        return Run(new_row, new_run, run.layout, run.model, False, False)


# --------------------------------------------------------------------------- prompts


def ask(prompt: str, keys: str, default: str) -> str:
    """Single-letter prompt; empty input returns ``default``."""
    while True:
        flush_console()
        raw = input(f"{prompt}: ").strip().lower()
        if raw == "":
            return default
        if raw[0] in keys:
            return raw[0]
        print(f"  Enter one of: {', '.join(keys)}")


def ask_text(prompt: str, required: bool = False) -> str:
    while True:
        flush_console()
        text = input(f"{prompt}: ").strip()
        if text or not required:
            return text
        print("  Required.")


def ask_attempts(counted: int, grasped: str) -> int:
    """Total grasp attempts for the whole run, defaulting to the live count."""
    low = 1 if grasped == "Y" else 0
    while True:
        flush_console()
        raw = input(f"  Grasp attempts, whole run (counted {counted}; Enter = {counted}): ").strip()
        n = counted if raw == "" else int(raw) if raw.isdigit() else -1
        if n >= low:
            return n
        print("  Grasped=Y needs at least 1 attempt." if n >= 0 else "  Enter a whole number >= 0.")


def score_trial(voice: Voice, counter: AttemptCounter) -> Score:
    """Score the WHOLE run, retries included, using the workbook's definitions."""
    voice.say("Score the run.", wait=False)
    while True:
        s = Score()
        g = ""
        while g == "":
            g = ask("  Grasped on ANY attempt? lifted clear and held 1 s  [y]es / [n]o / [i]nvalid run", "yni", "")
        if g == "i":
            s.failure, s.end_reason = "invalid-run", "invalid run"
            s.notes = ask_text("  Invalid-run reason (required)", required=True)
            return s
        s.grasped = g.upper()
        p = "n"
        if s.grasped == "Y":
            p = ""
            while p == "":
                p = ask("  Placed eventually? inside the bowl for 2 s  [y]es / [n]o", "yn", "")
        s.placed = p.upper()
        s.attempts = ask_attempts(counter.count, s.grasped)

        detail = ""
        if s.success:
            s.end_reason = "placed"
            s.failure = "None"
            hint = "describe the recovered misses / drops" if s.attempts > 1 else "optional"
            detail = ask_text(f"  Notes ({hint})")
        else:
            menu = "  ".join(f"[{k}] {v}" for k, v in END_REASONS.items())
            default = "l" if counter.limit_hit else ""
            r = ""
            while r == "":
                r = ask(f"  How did the run end?  {menu}{'  (Enter = l)' if default else ''}", "".join(END_REASONS), default)
            s.end_reason = END_REASONS[r]
            if r in "sa":
                s.failure = "safety-stop / other"  # interventions and assistance are failed autonomous runs
            else:
                choices = FAIL_GRASPED if s.grasped == "Y" else FAIL_NO_GRASP
                options = "  ".join(f"[{i}] {c}" for i, c in enumerate(choices, 1))
                while not s.failure:
                    flush_console()
                    raw = input(f"  Final failure mode  {options}: ").strip()
                    if raw.isdigit() and 1 <= int(raw) <= len(choices):
                        s.failure = choices[int(raw) - 1]
            need = s.failure == "safety-stop / other"
            detail = ask_text(f"  Notes ({'required: what happened' if need else 'optional'})", required=need)
        s.notes = "; ".join(x for x in (f"ended: {s.end_reason}" if not s.success else "", detail) if x)

        summary = f"Grasped={s.grasped} Placed={s.placed} attempts={s.attempts}"
        summary += " -> SUCCESS" if s.success else f" failure={s.failure}"
        if ask(f"  {summary}{' | ' + s.notes if s.notes else ''}  [Enter] save / [e] re-enter", "e", "s") == "s":
            return s


# --------------------------------------------------------------------------- policies


@dataclass
class Policy:
    name: str
    ctx: RolloutContext
    strategy: EpisodicStrategy


def build_policy(name: str, args, robot_cfg, hardware: HardwareContext | None) -> Policy:
    path = args.act_path if name == "ACT" else args.smolvla_path
    policy_cfg = PreTrainedConfig.from_pretrained(path)
    policy_cfg.pretrained_path = path
    policy_cfg.device = args.device
    policy_cfg.use_amp = not args.no_amp
    if name == "SmolVLA" and args.denoise_steps > 0:
        policy_cfg.num_steps = args.denoise_steps

    repo_id = f"{args.repo_prefix}-{name.lower()}-c{args.condition}"
    root = HF_LEROBOT_HOME / repo_id
    resume = (root / "meta" / "info.json").exists()
    rtc = name == "SmolVLA" and args.smolvla_inference == "rtc"
    cfg = RolloutConfig(
        robot=robot_cfg,
        policy=policy_cfg,
        strategy=EpisodicStrategyConfig(),
        inference=RTCInferenceConfig(
            rtc=RTCConfig(execution_horizon=args.rtc_execution_horizon), queue_threshold=args.rtc_queue_threshold
        )
        if rtc
        else SyncInferenceConfig(),
        dataset=DatasetRecordConfig(
            repo_id=repo_id,
            single_task=args.task,
            root=root if resume else None,
            fps=args.fps,
            num_episodes=1000,
            push_to_hub=args.push_to_hub,
            no_stamp=True,
        ),
        fps=args.fps,
        device=args.device,
        task=args.task,
        display_cameras=not args.no_display,
        play_sounds=False,
        resume=resume,
        rename_map=dict(args.smolvla_rename) if name == "SmolVLA" else {},
    )
    ctx = build_rollout_context(cfg, Event(), hardware=hardware)
    strategy = EpisodicStrategy(cfg.strategy)
    strategy._init_engine(ctx)
    strategy._engine.pause()  # RTC: keep the background thread idle until this model's trial starts
    logging.info(
        "%s ready (%s inference): %s -> %s (%d episodes)",
        name, cfg.inference.type, path, repo_id, ctx.data.dataset.num_episodes,
    )
    return Policy(name, ctx, strategy)


def warm_up(p: Policy, passes: int = 2) -> None:
    """Run a few real inferences without moving the arm, so trial 1 doesn't start with a stall."""
    ctx = p.ctx
    engine = ctx.policy.inference
    obs = ctx.processors.robot_observation_processor(ctx.hardware.robot_wrapper.get_observation())
    if isinstance(engine, RTCInferenceEngine):
        # RTC's get_action only pops its queue, so call the policy the way the RTC thread does.
        policy, device = ctx.policy.policy, ctx.runtime.cfg.device
        task, robot_type = ctx.runtime.cfg.task, ctx.hardware.robot_wrapper.robot_type
        with torch.inference_mode():
            for _ in range(passes):
                batch = prepare_observation_for_inference(
                    build_dataset_frame(ctx.data.hw_features, obs, prefix="observation"), torch.device(device), task, robot_type
                )
                batch["task"] = [task]
                policy.predict_action_chunk(ctx.policy.preprocessor(batch))
    else:
        frame = build_dataset_frame(ctx.data.dataset_features, obs, prefix=OBS_STR)
        for _ in range(passes):
            engine.get_action(frame)
    engine.reset()


def run_trial(p: Policy, events: dict, counter: AttemptCounter) -> str:
    """Run one policy episode. Returns 'done', 'redo' or 'stop'."""
    s = p.strategy
    s._engine.reset()
    s._interpolator.reset()
    s._cached_obs_processed = None
    if isinstance(s._engine, RTCInferenceEngine):
        # Drop the last frame of the previous trial so RTC's first chunk is planned from the
        # current scene, not from where the arm ended last time.
        s._engine.notify_observation(None)
    s._engine.resume()
    # The global key listener also maps n / r / q (typed at the prompts) to episode controls.
    for k in events:
        events[k] = False
    counter.start()
    try:
        s._policy_loop(
            ctx=p.ctx,
            robot=p.ctx.hardware.robot_wrapper,
            events=events,
            features=p.ctx.data.dataset_features,
            fps=p.ctx.runtime.cfg.fps,
            control_time_s=-1,
            dataset=p.ctx.data.dataset,
            single_task=p.ctx.runtime.cfg.task,
        )
    finally:
        counter.stop()
        s._engine.pause()  # RTC: stop background inference while the other model runs
    if p.ctx.policy.inference.failed:
        raise RuntimeError(f"{p.name} inference thread failed; see the RTC error above.")
    if events["stop_recording"]:
        return "stop"
    return "redo" if events["rerecord_episode"] else "done"


# --------------------------------------------------------------------------- session


def log_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            header, old_rows = reader.fieldnames or [], list(reader)
        if not set(header) <= set(row):  # older protocol's columns: keep it, start a fresh log
            path.rename(path.with_name(f"{path.stem}_{datetime.now():%Y%m%d-%H%M%S}{path.suffix}"))
        elif header != list(row):  # new columns only: rewrite with them
            for old in old_rows:
                old.setdefault("inference", "sync")  # every run before --smolvla-inference existed was sync
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerows(old_rows)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def announce(voice: Voice, run: Run, runs: list[Run], condition: int, total: int) -> None:
    partner_done = any(r.layout == run.layout and r.model != run.model and r.valid for r in runs)
    own_invalid = any(r.layout == run.layout and r.model == run.model and r.scored and not r.valid for r in runs)
    if partner_done or own_invalid:
        voice.say(
            f"Run {run.run} of {total}. Layout {run.layout}. Restore the photographed layout, "
            f"same position and cube rotation. Model: {run.model}.",
            wait=False,
        )
    else:
        voice.say(
            f"Run {run.run} of {total}. New layout {run.layout}. {SETUP[condition - 1]} "
            f"Photograph the layout. {run.model} goes first.",
            wait=False,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", type=int, choices=range(1, 5), required=True, help="workbook tab, 1-4")
    p.add_argument("--workbook", type=Path, default=WORKBOOK)
    p.add_argument("--act-path", required=True)
    p.add_argument("--smolvla-path", required=True)
    p.add_argument(
        "--smolvla-rename",
        default="observation.images.top_cam:observation.images.camera1,observation.images.gripper_cam:observation.images.camera2",
        type=lambda s: [tuple(kv.split(":", 1)) for kv in s.split(",") if kv],
    )
    p.add_argument("--denoise-steps", type=int, default=0, help="SmolVLA only; 0 keeps the checkpoint's value")
    p.add_argument("--task", default="Pick up the cube and place it in the box")
    p.add_argument("--max-attempts", type=int, default=0, help="common stopping rule for both models; 0 = no limit")
    p.add_argument("--smolvla-inference", choices=("sync", "rtc"), default="sync", help="ACT always runs sync")
    # RTC knobs (defaults = lerobot's). A new chunk is requested once <= queue-threshold actions remain;
    # the new chunk is steered toward the old plan for its first execution-horizon steps. Inference takes
    # ~10 steps here, so the threshold must stay above ~12 or the queue runs dry and the pauses return.
    p.add_argument("--rtc-execution-horizon", type=int, default=10)
    p.add_argument("--rtc-queue-threshold", type=int, default=30)
    p.add_argument("--repo-prefix", default="aakashv100/eval_bench")
    p.add_argument("--push-to-hub", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--port", default="COM3")
    p.add_argument("--robot-id", default="my_so_arm")
    p.add_argument("--calib-dir", default="./calibration/robots/so_follower")
    p.add_argument("--gripper-cam", type=int, default=0)
    p.add_argument("--top-cam", type=int, default=1)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--no-voice", action="store_true")
    p.add_argument("--voice-rate", type=int, default=1, help="SAPI rate, -10..10")
    p.add_argument("--log", type=Path, default=REPO_ROOT / "outputs" / "benchmark" / "benchmark_log.csv")
    return p.parse_args()


def main() -> int:
    register_third_party_plugins()
    init_logging()
    # RTC warns at every chunk handoff when its rounded-up latency estimate is one step above the
    # actions actually consumed (it then skips that one extra action); ~3x per second it buries the prompts.
    logging.getLogger("lerobot.policies.rtc.action_queue").setLevel(logging.ERROR)
    args = parse_args()
    voice = Voice(not args.no_voice, args.voice_rate)
    sheet = Scoresheet(args.workbook, args.condition, voice)
    condition_name = CONDITIONS[args.condition - 1][1]
    limit_text = f"{args.max_attempts} grasp attempts" if args.max_attempts else "no attempt limit"

    runs = sheet.runs()
    pending = [r for r in runs if not r.scored]
    total = len([r for r in runs if r.run <= 40]) or len(runs)
    if not pending:
        voice.say(f"Condition {args.condition} is fully scored. Nothing to run.")
        return 0
    print(f"\n{condition_name}: {len(runs) - len(pending)} scored, {len(pending)} to go (next: run {pending[0].run}).")
    print(f"Stopping rule: {limit_text} (keep it the same for both models and all conditions).")
    smolvla_mode = (
        f"rtc h{args.rtc_execution_horizon} q{args.rtc_queue_threshold}" if args.smolvla_inference == "rtc" else "sync"
    )
    print(f"Inference: ACT sync, SmolVLA {smolvla_mode}.")

    cameras = {
        "gripper_cam": OpenCVCameraConfig(index_or_path=args.gripper_cam, width=640, height=480, fps=args.fps, fourcc="MJPG"),
        "top_cam": OpenCVCameraConfig(index_or_path=args.top_cam, width=640, height=480, fps=args.fps, fourcc="MJPG"),
    }
    robot_cfg = SO101FollowerConfig(port=args.port, id=args.robot_id, calibration_dir=Path(args.calib_dir), cameras=cameras)

    voice.say("Loading both models and connecting the robot. Keep clear of the arm.", wait=False)
    policies: dict[str, Policy] = {}
    listener = counter = None
    try:
        policies["ACT"] = build_policy("ACT", args, robot_cfg, hardware=None)
        hardware = policies["ACT"].ctx.hardware
        policies["SmolVLA"] = build_policy("SmolVLA", args, robot_cfg, hardware=hardware)
        for p in policies.values():
            warm_up(p)
        listener, events = init_keyboard_listener()
        counter = AttemptCounter(voice, events, args.max_attempts)

        with contextlib.ExitStack() as stack:
            for p in policies.values():
                stack.enter_context(VideoEncodingManager(p.ctx.data.dataset))
            voice.say(
                f"Ready. Condition {args.condition}: {condition_name}. Retries are allowed, {limit_text}. "
                f"Up arrow for every grasp attempt, down arrow to undo. Right arrow ends a trial, "
                f"left arrow redoes it, escape stops the session."
            )

            queue = list(pending)
            while queue:
                run = queue.pop(0)
                policy = policies[run.model]
                dataset = policy.ctx.data.dataset
                print(f"\n{'-' * 60}\nRun {run.run}  |  layout {run.layout}  |  {run.model}\n{'-' * 60}")
                announce(voice, run, runs, args.condition, total)

                action = ask(f"Start run {run.run} ({run.model}, {run.layout})?  [Enter] start / s skip / q quit", "sq", "g")
                if action == "q":
                    break
                if action == "s":
                    voice.say(f"Skipping run {run.run}. It stays unscored.", wait=False)
                    continue

                voice.say(f"{run.model}. Hands clear.")
                t0 = time.perf_counter()
                outcome = run_trial(policy, events, counter)
                duration = time.perf_counter() - t0
                voice.say("Trial over. Returning home.", wait=False)
                EpisodicStrategy._return_to_initial_position(hardware, duration_s=2)

                if outcome != "done" or not dataset.has_pending_frames():
                    dataset.clear_episode_buffer()
                    if outcome == "stop":
                        voice.say(f"Stopping. Run {run.run} was not saved.")
                        break
                    voice.say(f"Discarded. Reset the layout and redo run {run.run}.")
                    queue.insert(0, run)
                    continue

                episode = dataset.num_episodes
                dataset.save_episode(parallel_encoding=False)
                score = score_trial(voice, counter)
                in_workbook = sheet.write(run, score)
                log_row(
                    args.log,
                    {
                        "time": datetime.now().isoformat(timespec="seconds"),
                        "condition": args.condition,
                        "run": run.run,
                        "layout": run.layout,
                        "model": run.model,
                        "grasped": score.grasped,
                        "placed": score.placed,
                        "grasp_attempts": score.attempts,
                        "attempts_counted_live": counter.count,
                        "failure_mode": score.failure,
                        "end_reason": score.end_reason,
                        "notes": score.notes,
                        "max_attempts_rule": args.max_attempts,
                        "inference": "sync" if run.model == "ACT" else smolvla_mode,
                        "dataset": dataset.repo_id,
                        "episode_index": episode,
                        "duration_s": round(duration, 1),
                        "in_workbook": in_workbook,
                    },
                )
                run.scored, run.valid = True, score.failure != "invalid-run"
                if not run.valid:
                    repeat = sheet.add_repeat(run) if in_workbook else None
                    if repeat is not None:
                        runs.append(repeat)
                        queue.insert(0, repeat)
                        voice.say(f"Invalid run logged. Run {repeat.run} repeats layout {run.layout} with {run.model}.")
                elif score.success:
                    recovered = " after recovery" if score.attempts > 1 else ""
                    voice.say(f"Run {run.run} saved. Success{recovered}.", wait=False)
                else:
                    voice.say(f"Run {run.run} saved.", wait=False)

            left = sum(not r.scored for r in runs)
            voice.say(f"Session over. {left} runs left in condition {args.condition}." if left else f"Condition {args.condition} complete.")
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    finally:
        if listener is not None:
            listener.stop()
        if counter is not None:
            counter.close()
        with contextlib.suppress(Exception):
            import cv2

            cv2.destroyWindow(CAMERA_WINDOW)
            cv2.waitKey(1)
        for p in policies.values():
            ds = p.ctx.data.dataset
            with contextlib.suppress(Exception):
                if ds.has_pending_frames():
                    ds.clear_episode_buffer()  # unscored partial trial: don't save it
            ds.finalize()
            if args.push_to_hub and ds.num_episodes:
                ds.push_to_hub(private=True)
            p.strategy._engine.stop()
        if policies:
            hw = policies["ACT"].ctx.hardware
            if hw.robot_wrapper.inner.is_connected:
                EpisodicStrategy._return_to_initial_position(hw)
                hw.robot_wrapper.inner.disconnect()
        voice.close()


if __name__ == "__main__":
    sys.exit(main())
