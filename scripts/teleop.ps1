<#
.SYNOPSIS
  Teleoperate the SO-101 follower (COM3) from the leader arm (COM4). Nothing is recorded.

.DESCRIPTION
  Wraps lerobot-teleoperate with this setup's ports, ids and calibration dirs. By default the arm runs
  without cameras (fastest start; enough for checking joints such as wrist_roll). Add -Cameras to show
  both camera feeds in Rerun.

  Ctrl+C stops. The follower keeps torque on its last pose until the script exits.

  Uses the existing calibration files; it never recalibrates. If a calibration prompt appears, answer
  no / press Ctrl+C: recalibrating the follower mid-benchmark changes what the policies see.

.EXAMPLE
  # Arm only, e.g. to check wrist_roll by hand
  .\scripts\teleop.ps1

.EXAMPLE
  # With both cameras (current numbering: gripper = 1, top = 0)
  .\scripts\teleop.ps1 -Cameras
#>
[CmdletBinding()]
param(
    [string]$Port         = "COM3",                         # follower
    [string]$RobotId      = "my_so_arm",
    [string]$CalibDir     = "./calibration/robots/so_follower",
    [string]$TeleopPort   = "COM4",                         # leader
    [string]$TeleopId     = "my_so_arm",
    [string]$TeleopCalib  = "./calibration/teleoperators/so_leader",
    [int]$Fps             = 30,
    [switch]$Cameras,                                       # stream both cameras to Rerun
    [int]$GripperCamIndex = 1,                              # swapped since the 10-25 USB re-plug
    [int]$TopCamIndex     = 0
)

$ErrorActionPreference = "Stop"

# Run from the repo root (parent of this script's folder) so relative paths resolve.
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Exe = Join-Path $RepoRoot ".venv\Scripts\lerobot-teleoperate.exe"
if (-not (Test-Path $Exe)) {
    throw "lerobot-teleoperate not found at $Exe. Activate/create the project venv first."
}
foreach ($p in @($Port, $TeleopPort)) {
    if (-not ([System.IO.Ports.SerialPort]::GetPortNames() -contains $p)) {
        throw "$p is not connected (present: $([System.IO.Ports.SerialPort]::GetPortNames() -join ', ')). Plug in the arm or pass -Port / -TeleopPort."
    }
}

$env:PATH = "$(Join-Path $RepoRoot '.venv\Scripts');$env:PATH"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$cmd = @(
    "--robot.type=so101_follower",
    "--robot.port=$Port",
    "--robot.id=$RobotId",
    "--robot.calibration_dir=$CalibDir",
    "--teleop.type=so101_leader",
    "--teleop.port=$TeleopPort",
    "--teleop.id=$TeleopId",
    "--teleop.calibration_dir=$TeleopCalib",
    "--fps=$Fps"
)
if ($Cameras) {
    $cmd += "--robot.cameras={gripper_cam: {type: opencv, index_or_path: $GripperCamIndex, width: 640, height: 480, fps: $Fps, fourcc: MJPG}, " +
            "top_cam: {type: opencv, index_or_path: $TopCamIndex, width: 640, height: 480, fps: $Fps, fourcc: MJPG}}"
    $cmd += "--display_data=true", "--display_compressed_images=true"
}

Write-Host "=== Teleop: leader $TeleopPort -> follower $Port $(if ($Cameras) { "(cameras: gripper=$GripperCamIndex top=$TopCamIndex)" } else { '(no cameras)' }) ===" -ForegroundColor Cyan
Write-Host "Ctrl+C to stop." -ForegroundColor DarkGray

# Python logging writes warnings to stderr; don't let that abort the run.
$ErrorActionPreference = "Continue"
$PSNativeCommandUseErrorActionPreference = $false

& $Exe @cmd
exit $LASTEXITCODE
