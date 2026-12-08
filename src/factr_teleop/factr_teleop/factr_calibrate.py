#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# Morpheus2 Fork of FACTR Teleop
# Copyright (C) 2026 Brian Huo
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
# ---------------------------------------------------------------------------
"""Interactive Dynamixel hardware check, calibration, and gravity-comp dry-run tool for FACTR."""

import argparse
import os
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pinocchio as pin
import yaml
from dynamixel_sdk.packet_handler import PacketHandler
from dynamixel_sdk.port_handler import PortHandler
from dynamixel_sdk.robotis_def import COMM_SUCCESS

import factr_teleop
from factr_teleop.dynamixel.driver import (
    ADDR_BAUD_RATE,
    ADDR_OPERATING_MODE,
    ADDR_PWM_LIMIT,
    ADDR_RETURN_DELAY_TIME,
    ADDR_TORQUE_ENABLE,
    BAUD_RATE_TO_CODE,
    CODE_TO_BAUD_RATE,
    CURRENT_CONTROL_MODE,
    TORQUE_DISABLE,
    DynamixelDriver,
)

SCAN_BAUD_RATES = (4000000, 1000000, 57600, 115200)


def list_serial_by_id(base_path: str = "/dev/serial/by-id") -> List[Tuple[str, str]]:
    """Return sorted (by_id_name, resolved_device_path) entries for attached serial devices."""
    if not os.path.isdir(base_path):
        return []
    entries = []
    for name in sorted(os.listdir(base_path)):
        full = os.path.join(base_path, name)
        entries.append((name, os.path.realpath(full)))
    return entries


def check_usb_latency_timer(
    port_path: str, sys_usb_serial_root: str = "/sys/bus/usb-serial/devices"
) -> Tuple[Optional[str], Optional[int]]:
    """Return (ttyUSB_name, latency_timer_ms) for a serial device path if available."""
    resolved = os.path.realpath(port_path)
    tty_name = os.path.basename(resolved)
    if not tty_name.startswith("ttyUSB"):
        return None, None
    timer_path = os.path.join(sys_usb_serial_root, tty_name, "latency_timer")
    if not os.path.exists(timer_path):
        return tty_name, None
    try:
        with open(timer_path, "r") as f:
            return tty_name, int(f.read().strip())
    except (OSError, ValueError):
        return tty_name, None


def compute_joint_offsets(
    raw_positions: Sequence[float],
    calibration_joint_pos: Sequence[float],
    joint_signs: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute FACTR pi/2-snapped Dynamixel offsets for arm joints + zero offset for gripper.

    Returns:
        offsets: Array of shape (num_arm_joints + 1,)
        aligned_arm: Resulting aligned arm angles (rad)
        abs_errors: Per-joint residual error against calibration_joint_pos (rad)
    """
    raw_arr = np.asarray(raw_positions, dtype=float)
    cal_arr = np.asarray(calibration_joint_pos, dtype=float)
    signs = np.asarray(joint_signs, dtype=float)
    num_arm = len(cal_arr)
    if len(raw_arr) < num_arm + 1 or len(signs) < num_arm + 1:
        raise ValueError("raw_positions and joint_signs must cover all arm joints + gripper.")

    candidates = np.linspace(-20 * np.pi, 20 * np.pi, 20 * 4 + 1)
    offsets = []
    for i in range(num_arm):
        errs = np.abs(signs[i] * (raw_arr[i] - candidates) - cal_arr[i])
        offsets.append(float(candidates[int(np.argmin(errs))]))
    offsets.append(float(raw_arr[-1]))
    offsets_arr = np.asarray(offsets, dtype=float)
    aligned_arm = (raw_arr[:num_arm] - offsets_arr[:num_arm]) * signs[:num_arm]
    abs_errors = np.abs(aligned_arm - cal_arr)
    return offsets_arr, aligned_arm, abs_errors


def infer_joint_sign(delta_raw: float, expected_direction: int = 1) -> int:
    """Infer Dynamixel sign (+1 or -1) from raw delta during positive follower-convention motion."""
    if abs(delta_raw) < 1e-4:
        raise ValueError("Joint delta too small to determine sign.")
    sign = 1 if delta_raw >= 0.0 else -1
    return sign if expected_direction >= 0 else -sign


def _load_config(config_file: str) -> dict:
    cfg_path = config_file if os.path.isabs(config_file) else os.path.join(
        os.path.dirname(factr_teleop.__file__), "configs", config_file
    )
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)


def _probe_bus(port_path: str, ids: Sequence[int], bauds: Sequence[int]):
    """Probe Dynamixel IDs across baud rates and return status dicts."""
    packet_handler = PacketHandler(2.0)
    results = {}
    for baud in bauds:
        port_handler = PortHandler(port_path)
        if not port_handler.openPort() or not port_handler.setBaudRate(baud):
            continue
        try:
            for dxl_id in ids:
                if dxl_id in results:
                    continue
                model_num, comm, err = packet_handler.ping(port_handler, dxl_id)
                if comm == COMM_SUCCESS and err == 0:
                    op_mode, _, _ = packet_handler.read1ByteTxRx(port_handler, dxl_id, ADDR_OPERATING_MODE)
                    baud_code, _, _ = packet_handler.read1ByteTxRx(port_handler, dxl_id, ADDR_BAUD_RATE)
                    ret_delay, _, _ = packet_handler.read1ByteTxRx(port_handler, dxl_id, ADDR_RETURN_DELAY_TIME)
                    pwm_lim, _, _ = packet_handler.read2ByteTxRx(port_handler, dxl_id, ADDR_PWM_LIMIT)
                    results[dxl_id] = {
                        "baud": baud,
                        "reported_baud": CODE_TO_BAUD_RATE.get(baud_code, f"code:{baud_code}"),
                        "model_number": model_num,
                        "operating_mode": op_mode,
                        "return_delay_time": ret_delay,
                        "pwm_limit": pwm_lim,
                    }
        finally:
            port_handler.closePort()
    return results


def _configure_servos(port_path: str, found_map: dict, target_baud: int = 4000000):
    """Set Baud Rate (4 Mbps) and Return Delay Time (0) on detected servos (torque disabled)."""
    baud_code = BAUD_RATE_TO_CODE[target_baud]
    packet_handler = PacketHandler(2.0)
    by_baud = {}
    for dxl_id, info in found_map.items():
        by_baud.setdefault(info["baud"], []).append(dxl_id)

    for baud, dxl_ids in by_baud.items():
        port_handler = PortHandler(port_path)
        if not port_handler.openPort() or not port_handler.setBaudRate(baud):
            raise RuntimeError(f"Failed to open {port_path} at {baud} bps")
        try:
            for dxl_id in dxl_ids:
                packet_handler.write1ByteTxRx(port_handler, dxl_id, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
                packet_handler.write1ByteTxRx(port_handler, dxl_id, ADDR_RETURN_DELAY_TIME, 0)
                if baud != target_baud:
                    packet_handler.write1ByteTxRx(port_handler, dxl_id, ADDR_BAUD_RATE, baud_code)
                print(f"  Configured ID {dxl_id}: Return Delay Time = 0, Baud Rate = {target_baud} bps")
        finally:
            port_handler.closePort()


def _run_interactive_sign_check(driver: DynamixelDriver, joint_names: Sequence[str], current_signs: Sequence[int]):
    """Guide operator through moving each joint to verify sign directions."""
    print("\n=== Interactive Joint Sign Verification (Torque Disabled) ===")
    print("For each joint, move it slightly in the follower's POSITIVE direction and press Enter (or 's' to skip).")
    verified_signs = list(current_signs)
    for idx in range(len(current_signs)):
        label = joint_names[idx] if idx < len(joint_names) else "gripper_trigger"
        raw_before, _ = driver.get_positions_and_velocities()
        resp = input(f"  [{idx + 1}/{len(current_signs)}] Hold '{label}' still, press Enter; or type 's' to skip: ").strip().lower()
        if resp == "s":
            continue
        input(f"    Move '{label}' in POSITIVE direction (~15 deg) and press Enter...")
        raw_after, _ = driver.get_positions_and_velocities()
        delta = float(raw_after[idx] - raw_before[idx])
        try:
            inferred = infer_joint_sign(delta)
            verified_signs[idx] = inferred
            print(f"    delta_raw={delta:+.3f} rad -> sign={inferred:+d} (was {current_signs[idx]:+d})")
        except ValueError:
            print(f"    delta_raw={delta:+.5f} rad too small; keeping existing sign={current_signs[idx]:+d}")
    return verified_signs


def _run_grav_comp_test(driver: DynamixelDriver, cfg: dict, offsets: np.ndarray):
    """Run isolated Pinocchio RNEA gravity compensation on the leader arm only."""
    urdf_path = os.path.join(
        os.path.dirname(factr_teleop.__file__), "urdf", cfg["arm_teleop"]["leader_urdf"]
    )
    pin_model = pin.buildModelFromUrdf(urdf_path)
    pin_data = pin_model.createData()
    num_arm = int(cfg["arm_teleop"]["num_arm_joints"])
    signs = np.asarray(cfg["dynamixel"]["joint_signs"], dtype=float)
    grav_gain = float(cfg["controller"]["gravity_comp"]["gain"])

    print("\n=== Isolated Gravity-Compensation Dry Run (Follower NOT Commanded) ===")
    print(f"URDF: {urdf_path}, gravity_comp.gain={grav_gain}")
    print("Enabling leader torque in 1s. Press Ctrl+C to disable torque and exit.")
    time.sleep(1.0)

    driver.set_torque_mode(False)
    driver.set_operating_mode(CURRENT_CONTROL_MODE)
    driver.set_torque_mode(True)
    dt = 1.0 / min(float(cfg["controller"].get("frequency", 500)), 250.0)
    try:
        while True:
            raw_pos, raw_vel = driver.get_positions_and_velocities()
            q_arm = (raw_pos[:num_arm] - offsets[:num_arm]) * signs[:num_arm]
            qd_arm = raw_vel[:num_arm] * signs[:num_arm]
            tau_g = pin.rnea(pin_model, pin_data, q_arm, qd_arm, np.zeros_like(qd_arm)) * grav_gain
            full_tau = np.append(tau_g, 0.0) * signs
            driver.set_torque(full_tau)
            time.sleep(dt)
    except KeyboardInterrupt:
        print("\nStopping gravity-compensation test...")
    finally:
        driver.set_torque(np.zeros(len(signs)))
        driver.set_torque_mode(False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Calibrate and verify FACTR Dynamixel leader hardware.")
    parser.add_argument("--config", default="ur5e.yaml", help="Config YAML name under factr_teleop/configs or absolute path")
    parser.add_argument("--port", default=None, help="Override serial port path (default: dynamixel_port in config)")
    parser.add_argument("--baud", type=int, default=4000000, help="Target Dynamixel baud rate (default: 4000000)")
    parser.add_argument("--scan-baud", action="store_true", help="Scan common baud rates if servos do not respond at --baud")
    parser.add_argument("--configure-servos", action="store_true", help="Write 4 Mbps baud rate & Return Delay=0 to detected servos")
    parser.add_argument("--sign-check", action="store_true", help="Run interactive joint direction check")
    parser.add_argument("--grav-comp-test", action="store_true", help="Run isolated leader-only Pinocchio gravity-comp test")
    args = parser.parse_args(argv)

    cfg = _load_config(args.config)
    ports = list_serial_by_id()
    print("=== Detected /dev/serial/by-id Devices ===")
    if ports:
        for name, target in ports:
            print(f"  - {name} -> {target}")
    else:
        print("  (none found)")

    port_name = args.port or os.path.join("/dev/serial/by-id", cfg["dynamixel"]["dynamixel_port"])
    if args.port is None and not os.path.exists(port_name) and len(ports) == 1:
        print(f"\nConfigured port '{cfg['dynamixel']['dynamixel_port']}' not present; using sole detected adapter '{ports[0][0]}'.")
        port_name = os.path.join("/dev/serial/by-id", ports[0][0])

    if not os.path.exists(port_name):
        print(f"\n[ERROR] Serial port not found: {port_name}")
        print("Ensure the FTDI USB adapter is plugged in and exposed to Docker (/dev/serial/by-id).")
        return 1

    tty_name, latency = check_usb_latency_timer(port_name)
    print(f"\nUsing port: {port_name} (tty={tty_name}, latency_timer={latency} ms)")
    if latency is not None and latency != 1:
        print(f"[WARNING] {tty_name} latency_timer={latency} ms (must be 1 ms for 500 Hz control).")
        print(f"Run on host: echo 1 | sudo tee /sys/bus/usb-serial/devices/{tty_name}/latency_timer")

    servo_types = cfg["dynamixel"]["servo_types"]
    ids = list(range(1, len(servo_types) + 1))
    bauds = SCAN_BAUD_RATES if args.scan_baud else (args.baud,)
    found = _probe_bus(port_name, ids, bauds)
    print(f"\n=== Dynamixel Bus Probe ({len(found)}/{len(ids)} servos responded) ===")
    for dxl_id in ids:
        info = found.get(dxl_id)
        if info is None:
            print(f"  ID {dxl_id} ({servo_types[dxl_id - 1]}): NOT FOUND")
        else:
            print(
                f"  ID {dxl_id} ({servo_types[dxl_id - 1]}): baud={info['baud']} (reg={info['reported_baud']}), "
                f"mode={info['operating_mode']}, return_delay={info['return_delay_time']}, pwm_limit={info['pwm_limit']}"
            )

    if len(found) != len(ids):
        print("\nTip: retry with `--scan-baud` if servos are still at factory 57600 / 1000000 bps.")
        return 1

    if args.configure_servos:
        confirm = input(f"\nWrite Return Delay=0 and Baud={args.baud} to IDs {ids}? [y/N]: ").strip().lower()
        if confirm == "y":
            _configure_servos(port_name, found, target_baud=args.baud)

    driver = DynamixelDriver(ids, servo_types, port=port_name, baudrate=args.baud)
    try:
        driver.set_torque_mode(False)
        raw_pos, _ = driver.get_positions_and_velocities()
        cal_pos = cfg["arm_teleop"]["initialization"]["calibration_joint_pos"]
        signs = cfg["dynamixel"]["joint_signs"]
        offsets, aligned_arm, errs = compute_joint_offsets(raw_pos, cal_pos, signs)
        print("\n=== Calibration & Offset Check (Torque Disabled) ===")
        print(f"  raw_positions_rad : {[round(float(v), 4) for v in raw_pos]}")
        print(f"  computed_offsets  : {[round(float(v), 4) for v in offsets]}")
        print(f"  aligned_arm_rad   : {[round(float(v), 4) for v in aligned_arm]}")
        print(f"  residual_err_rad  : {[round(float(v), 4) for v in errs]} (max={float(np.max(errs)):.4f})")

        if args.sign_check:
            new_signs = _run_interactive_sign_check(
                driver, cfg["arm_teleop"].get("follower_joint_names", []), signs
            )
            print(f"\nSuggested YAML snippet for {args.config}:")
            print(f'  dynamixel_port: "{os.path.basename(port_name)}"')
            print(f"  joint_signs: {new_signs}")
            cfg["dynamixel"]["joint_signs"] = new_signs
            offsets, _, _ = compute_joint_offsets(raw_pos, cal_pos, new_signs)

        if args.grav_comp_test:
            _run_grav_comp_test(driver, cfg, offsets)
    finally:
        driver.set_torque_mode(False)
        driver.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
