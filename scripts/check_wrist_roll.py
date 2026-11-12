"""Read-only health and calibration check of the follower arm's servos (default: wrist_roll).

Opens the bus without enabling torque, so nothing moves. Saves a JSON snapshot; with --compare,
diffs a new snapshot against an earlier one (e.g. before/after touching the hardware).

  python scripts/check_wrist_roll.py --save outputs/benchmark/wrist_roll_before.json
  python scripts/check_wrist_roll.py --compare outputs/benchmark/wrist_roll_before.json
"""

import argparse
import json
import time
from pathlib import Path

from lerobot.robots.so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SO101Follower

REGISTERS = ["Homing_Offset", "Min_Position_Limit", "Max_Position_Limit", "Torque_Enable", "Present_Position",
             "Present_Load", "Present_Current", "Present_Voltage", "Present_Temperature", "Status"]
CONFIG = ["Homing_Offset", "Min_Position_Limit", "Max_Position_Limit"]  # EEPROM: must not change mid-benchmark


def snapshot(port, motor, samples=30):
    robot = SO101Follower(SO101FollowerConfig(port=port, id="my_so_arm", calibration_dir=Path("calibration/robots/so_follower"), cameras={}))
    bus = robot.bus
    bus.connect()  # ping only: no configure(), no torque
    try:
        snap = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "motor": motor, "calibration_file": bus.calibration[motor].__dict__}
        for reg in REGISTERS:
            snap[reg] = bus.read(reg, motor, normalize=False)
        pos = []
        for _ in range(samples):  # position noise while resting
            pos.append(bus.read("Present_Position", motor, normalize=False)); time.sleep(0.02)
        snap["position_spread"] = max(pos) - min(pos)
        snap["Present_Position_normalized"] = bus.read("Present_Position", motor)
        return snap
    finally:
        bus.disconnect(disable_torque=False)


def show(s):
    cal = s["calibration_file"]
    print(f"{s['motor']} @ {s['time']}")
    print(f"  calibration file : homing_offset {cal['homing_offset']}, range {cal['range_min']}-{cal['range_max']}")
    print(f"  servo EEPROM     : Homing_Offset {s['Homing_Offset']}, limits {s['Min_Position_Limit']}-{s['Max_Position_Limit']}"
          f"  -> {'MATCHES file' if s['Homing_Offset'] == cal['homing_offset'] else 'DIFFERS from file'}")
    print(f"  position         : raw {s['Present_Position']} (normalized {s['Present_Position_normalized']:.1f}), resting jitter {s['position_spread']} ticks")
    print(f"  health           : {s['Present_Voltage'] / 10:.1f} V, {s['Present_Temperature']} C, load {s['Present_Load']}, current {s['Present_Current']}, "
          f"status 0x{s['Status']:02x}{' (no error flags)' if s['Status'] == 0 else ' (ERROR FLAGS SET)'}, torque {'on' if s['Torque_Enable'] else 'off'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="COM3")
    p.add_argument("--motor", default="wrist_roll")
    p.add_argument("--save", type=Path)
    p.add_argument("--compare", type=Path)
    a = p.parse_args()
    s = snapshot(a.port, a.motor)
    show(s)
    if a.save:
        a.save.parent.mkdir(parents=True, exist_ok=True)
        a.save.write_text(json.dumps(s, indent=2))
        print(f"  saved -> {a.save}")
    if a.compare:
        before = json.loads(a.compare.read_text())
        print(f"\nvs {a.compare} ({before['time']}):")
        for reg in CONFIG:
            same = before[reg] == s[reg]
            print(f"  {reg:<19} {before[reg]} -> {s[reg]}  {'same' if same else 'CHANGED: do not continue the benchmark until this is restored'}")
        print(f"  status              0x{before['Status']:02x} -> 0x{s['Status']:02x}")
