<#
.SYNOPSIS
  Run one condition of the paired ACT vs SmolVLA benchmark (ACT_SmolVLA_160_trial_benchmark.xlsx)
  with spoken setup instructions and a start prompt before every trial.

.DESCRIPTION
  Launches scripts/run_benchmark.py in the project venv. Both policies are loaded once on one
  robot connection and run in the workbook's paired order: each layout is run with ACT and
  SmolVLA back to back (ACT first on odd layouts, SmolVLA first on even ones).

  Per run:
    1. Voice: new layout (with the condition's setup rule) for the first model, or "restore the
       photographed layout, same position and cube rotation" for the second.
    2. Prompt: [Enter] start / s skip / q quit. Nothing moves until you press Enter.
    3. The policy runs with no time limit, and autonomous retries (re-grasps, recovery after the
       arm displaces the cube) stay inside the same run. Tap Up arrow for every grasp attempt
       (Down arrow undoes one); the count is spoken. Right arrow ends the trial, Left arrow
       discards it and redoes the same run, Esc stops the session (the trial is not saved).
    4. The arm returns home, the episode is saved, and you score the WHOLE run at the prompt:
       Grasped on any attempt (y/n/i = invalid run), Placed eventually (y/n), grasp attempts
       (pre-filled with the live count), how the run ended, final failure mode, notes.
    5. The score goes into the condition tab's blue cells including Grasp attempts (column I),
       plus outputs/benchmark/benchmark_log.csv (with end reason, stopping rule and dataset
       episode index). An invalid run gets a repeat row and is re-run straight away.

  -MaxAttempts N is the common stopping rule: the Up-arrow tap that would make attempt N+1 ends
  the trial instead. The workbook leaves the rule undecided; pick one value and use it for both
  models and every condition (0 = no limit, the default).

  The workbook is the progress record: run the same -Condition again to continue at the first
  unscored row. Close the workbook in Excel during a session (the script waits if it is locked).

  Episodes go to one eval dataset per model and condition: <RepoPrefix>-act-c<N> and
  <RepoPrefix>-smolvla-c<N>, continued automatically when the local copy exists.

.EXAMPLE
  # Condition 1 (fixed bowl, fixed cube)
  .\scripts\run_eval.ps1 -Condition 1

.EXAMPLE
  # Same, with a common stopping rule of 3 grasp attempts per run
  .\scripts\run_eval.ps1 -Condition 1 -MaxAttempts 3

.EXAMPLE
  # SmolVLA with Real-Time Chunking (ACT stays sync)
  .\scripts\run_eval.ps1 -Condition 4 -MaxAttempts 4 -SmolVLAInference rtc

.EXAMPLE
  # Sanity check: scratch copy of the workbook and throwaway datasets, wiped on every start.
  # Do run 1 (ACT) and run 2 (SmolVLA) on the same layout, then q at the next prompt.
  .\scripts\run_eval.ps1 -Condition 1 -Sanity

.EXAMPLE
  # Condition 4, quieter session without voice, push both datasets when done
  .\scripts\run_eval.ps1 -Condition 4 -NoVoice -PushToHub
#>
[CmdletBinding()]
param(
    # --- benchmark ---
    [Parameter(Mandatory = $true)]
    [ValidateRange(1, 4)]
    [int]$Condition,                                      # 1 fixed/fixed, 2 fixed bowl/varied cube, 3 varied bowl/fixed cube, 4 varied/varied
    [string]$Workbook    = "ACT_SmolVLA_160_trial_benchmark.xlsx",
    # Must match the training data's task string; SmolVLA is conditioned on it.
    [string]$Task        = "Pick up the cube and place it in the box",
    [ValidateRange(0, 100)]
    [int]$MaxAttempts    = 0,                             # grasp-attempt stopping rule, same for both models; 0 = none
    # rtc = Real-Time Chunking for SmolVLA (no ~0.3 s pause per chunk). ACT has no RTC and stays sync.
    # Conditions 1-3 were run with sync; a condition run with rtc is not directly comparable to them.
    [ValidateSet("sync", "rtc")]
    [string]$SmolVLAInference = "sync",
    # RTC tuning (only with -SmolVLAInference rtc; defaults = lerobot's). With the defaults each new chunk
    # is only steered over the ~10 steps RTC skips anyway, and a new chunk is sampled every ~10 actions,
    # which made grasping erratic. Higher horizon = smoother handoffs; lower threshold = fewer replans
    # (keep it above ~12: one inference takes ~10 steps here).
    [ValidateRange(1, 50)]
    [int]$RtcExecutionHorizon = 10,
    [ValidateRange(1, 50)]
    [int]$RtcQueueThreshold   = 30,
    [string]$RepoPrefix  = "aakashv100/eval_bench",
    [switch]$PushToHub,
    [switch]$Sanity,                                      # scratch workbook copy + eval_sanity-bench datasets, reset each start

    # --- models (the checkpoints locked in the workbook's Instructions tab) ---
    [string]$ActCheckpoint     = "outputs/train/act_so101_pick_place_random/checkpoints/030000/pretrained_model",
    # 020000, not last: last is a symlink to it and could move.
    [string]$SmolVLACheckpoint = "outputs/train/smolvla_pick_place_random_places/checkpoints/020000/pretrained_model",
    [string]$Device      = "cuda",
    [switch]$NoAmp,
    # SmolVLA flow-matching denoise steps; 0 keeps the checkpoint's 10. Don't change mid-benchmark.
    [int]$DenoiseSteps   = 0,

    # --- robot / cameras ---
    [string]$Port        = "COM3",
    [string]$RobotId     = "my_so_arm",
    [string]$CalibDir    = "./calibration/robots/so_follower",
    [int]$GripperCamIndex = 0,
    [int]$TopCamIndex     = 1,
    [int]$Fps             = 30,
    [switch]$NoDisplay,                                   # hide the side-by-side camera window

    # --- voice ---
    [switch]$NoVoice,
    [ValidateRange(-10, 10)]
    [int]$VoiceRate      = 1
)

$ErrorActionPreference = "Stop"

# Run from the repo root (parent of this script's folder) so relative paths resolve.
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "venv python not found at $Python. Activate/create the project venv first."
}
foreach ($ckpt in @($ActCheckpoint, $SmolVLACheckpoint)) {
    if (-not (Test-Path "$ckpt/config.json")) {
        throw "Checkpoint not found: $ckpt (need the pretrained_model dir)."
    }
}
if (-not (Test-Path $Workbook)) {
    throw "Workbook not found: $Workbook (create it with scripts/make_paired_benchmark.py)."
}

$LogPath = "outputs/benchmark/benchmark_log.csv"
if ($Sanity) {
    # Leave the real scoresheet and benchmark datasets untouched: score into a fresh copy of the
    # workbook and record into throwaway datasets, all reset at the start of every sanity run.
    if ($PushToHub) { throw "-Sanity and -PushToHub are mutually exclusive." }
    $SanityDir = "outputs/benchmark/sanity"
    New-Item -ItemType Directory -Force $SanityDir | Out-Null
    Copy-Item -Force $Workbook "$SanityDir/sanity_benchmark.xlsx"
    $Workbook   = "$SanityDir/sanity_benchmark.xlsx"
    $LogPath    = "$SanityDir/sanity_log.csv"
    $RepoPrefix = "aakashv100/eval_sanity-bench"
    Remove-Item -Force -ErrorAction SilentlyContinue $LogPath
    foreach ($model in @("act", "smolvla")) {
        $cache = Join-Path $env:USERPROFILE ".cache\huggingface\lerobot\aakashv100\eval_sanity-bench-$model-c$Condition"
        if (Test-Path $cache) { Remove-Item -Recurse -Force -Confirm:$false $cache }
    }
}

# Force UTF-8 so console logging doesn't crash on cp1252 Windows shells.
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

# One CPU thread for torch/OpenMP. The default (one per core) spins idle threads: measured
# 19 of 24 cores busy for no speed gain, which starved the cameras and held the control loop
# at ~16 Hz. With 1 thread the same policy loop runs at full rate on 0.2 cores.
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"

$cmd = @(
    "scripts/run_benchmark.py",
    "--condition", $Condition,
    "--workbook", $Workbook,
    "--task", $Task,
    "--max-attempts", $MaxAttempts,
    "--smolvla-inference", $SmolVLAInference,
    "--rtc-execution-horizon", $RtcExecutionHorizon,
    "--rtc-queue-threshold", $RtcQueueThreshold,
    "--repo-prefix", $RepoPrefix,
    "--log", $LogPath,
    "--act-path", $ActCheckpoint,
    "--smolvla-path", $SmolVLACheckpoint,
    "--device", $Device,
    "--denoise-steps", $DenoiseSteps,
    "--port", $Port,
    "--robot-id", $RobotId,
    "--calib-dir", $CalibDir,
    "--gripper-cam", $GripperCamIndex,
    "--top-cam", $TopCamIndex,
    "--fps", $Fps,
    "--voice-rate", $VoiceRate
)
if ($NoAmp)     { $cmd += "--no-amp" }
if ($NoDisplay) { $cmd += "--no-display" }
if ($NoVoice)   { $cmd += "--no-voice" }
if ($PushToHub) { $cmd += "--push-to-hub" }

Write-Host "=== Paired benchmark: condition $Condition$(if ($Sanity) { ' (SANITY - scratch workbook)' }) ===" -ForegroundColor Cyan
Write-Host "workbook: $Workbook"
Write-Host "ACT     : $ActCheckpoint"
Write-Host "SmolVLA : $SmolVLACheckpoint"
Write-Host "task    : $Task"
Write-Host "stopping: $(if ($MaxAttempts) { "$MaxAttempts grasp attempts" } else { 'no attempt limit' }) (same for both models)"
Write-Host "infer   : ACT sync, SmolVLA $SmolVLAInference$(if ($SmolVLAInference -eq 'rtc') { " (horizon $RtcExecutionHorizon, queue threshold $RtcQueueThreshold)" })" -ForegroundColor $(if ($SmolVLAInference -eq "rtc") { "Yellow" } else { "Gray" })
Write-Host "datasets: $RepoPrefix-{act,smolvla}-c$Condition"
Write-Host ""
Write-Host "$Python $($cmd -join ' ')" -ForegroundColor DarkGray
Write-Host ""

# Python logging writes warnings to stderr; don't let that abort the run.
$ErrorActionPreference = "Continue"
$PSNativeCommandUseErrorActionPreference = $false

& $Python @cmd
exit $LASTEXITCODE
