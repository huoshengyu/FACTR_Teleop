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

"""
Interactive terminal controller for simulated FACTR leader teleoperation.

Publishes JointState commands on 'leader/joint_states' (relative to namespace)
and displays live feedback torques from 'leader/feedback_torques'.

Supports:
  - Interactive keyboard jogging (1-6 select joint, +/- or w/s move, 0 reset, p sweep demo)
  - Non-interactive preset/sweep test modes (--sweep / --once) for automated testing
"""

import argparse
import os
import sys
import threading
import time
import yaml

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

import factr_teleop


class FACTRSimLeader(Node):
    """Publishes interactive simulated leader joint states to drive mock FACTR teleop."""

    def __init__(self, config_file: str = "vx300s.yaml", rate_hz: float = 50.0, interactive: bool = True):
        super().__init__("factr_sim_leader")

        self.declare_parameter("config_file", config_file)
        self.declare_parameter("leader_joint_state_topic", "leader/joint_states")
        self.declare_parameter("leader_torque_topic", "leader/feedback_torques")

        cfg_name = self.get_parameter("config_file").value
        cfg_path = os.path.join(os.path.dirname(factr_teleop.__file__), "configs", cfg_name)
        with open(cfg_path, "r") as f:
            self.config = yaml.safe_load(f)

        arm_cfg = self.config["arm_teleop"]
        self.num_arm_joints = int(arm_cfg["num_arm_joints"])
        self.joint_names = list(
            arm_cfg.get("follower_joint_names", [f"joint_{i+1}" for i in range(self.num_arm_joints)])
        )
        self.limits_min = np.array(arm_cfg["arm_joint_limits_min"], dtype=float)
        self.limits_max = np.array(arm_cfg["arm_joint_limits_max"], dtype=float)
        self.gripper_max = float(self.config.get("gripper_teleop", {}).get("actuation_range", 0.8))

        self.arm_pos = np.zeros(self.num_arm_joints, dtype=float)
        self.arm_vel = np.zeros(self.num_arm_joints, dtype=float)
        self.gripper_pos = 0.0
        self.selected_joint = 0
        self.step_size = 0.05
        self.sweep_active = False
        self.sweep_phase = 0.0
        self.latest_torques = None
        self.lock = threading.Lock()
        self.rate_hz = max(float(rate_hz), 1.0)
        self.dt = 1.0 / self.rate_hz

        leader_topic = self.get_parameter("leader_joint_state_topic").value
        torque_topic = self.get_parameter("leader_torque_topic").value

        self.pub = self.create_publisher(JointState, leader_topic, 10)
        self.torque_sub = self.create_subscription(JointState, torque_topic, self._torque_cb, 10)
        self.timer = self.create_timer(self.dt, self._timer_cb)

        self.get_logger().info(
            f"FACTRSimLeader started ({cfg_name}): publishing to '{leader_topic}', "
            f"monitoring '{torque_topic}'"
        )

        if interactive:
            self._key_thread = threading.Thread(target=self._keyboard_loop, daemon=True)
            self._key_thread.start()

    def _torque_cb(self, msg: JointState):
        with self.lock:
            self.latest_torques = list(msg.effort)

    def _timer_cb(self):
        with self.lock:
            if self.sweep_active:
                self.sweep_phase += self.dt
                target = 0.35 * np.sin(self.sweep_phase * 1.5)
                new_pos = np.zeros(self.num_arm_joints, dtype=float)
                new_pos[self.selected_joint] = target
                new_pos = np.clip(new_pos, self.limits_min, self.limits_max)
                self.arm_vel = (new_pos - self.arm_pos) / self.dt
                self.arm_pos = new_pos
            else:
                # Decay velocity to zero when idle
                self.arm_vel *= 0.0

            msg = self._build_msg(self.arm_pos, self.arm_vel, self.gripper_pos)

        self.pub.publish(msg)

    def _build_msg(self, arm_pos, arm_vel, gripper_pos) -> JointState:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names + ["gripper"]
        msg.position = [float(v) for v in arm_pos] + [float(gripper_pos)]
        msg.velocity = [float(v) for v in arm_vel] + [0.0]
        return msg

    def jog_joint(self, joint_idx: int, delta: float) -> None:
        with self.lock:
            self.sweep_active = False
            idx = max(0, min(joint_idx, self.num_arm_joints - 1))
            new_val = np.clip(self.arm_pos[idx] + delta, self.limits_min[idx], self.limits_max[idx])
            self.arm_vel[idx] = (new_val - self.arm_pos[idx]) / self.dt
            self.arm_pos[idx] = new_val
            msg = self._build_msg(self.arm_pos, self.arm_vel, self.gripper_pos)
        self.pub.publish(msg)

    def reset_home(self) -> None:
        with self.lock:
            self.sweep_active = False
            self.arm_vel = -self.arm_pos / self.dt
            self.arm_pos = np.zeros(self.num_arm_joints, dtype=float)
            self.gripper_pos = 0.0
            msg = self._build_msg(self.arm_pos, self.arm_vel, self.gripper_pos)
        self.pub.publish(msg)

    def _print_help(self):
        print(
            "\n=== FACTR Simulated Leader Keyboard Controls ===\n"
            "  1-6   : Select arm joint\n"
            "  w / + : Jog selected joint positive (+step)\n"
            "  s / - : Jog selected joint negative (-step)\n"
            "  o / c : Open / Close simulated gripper\n"
            "  [ / ] : Decrease / Increase step size\n"
            "  p     : Toggle sinusoidal sweep on selected joint\n"
            "  0     : Reset all joints to zero\n"
            "  i     : Print current joint positions & feedback torques\n"
            "  q     : Quit\n",
            flush=True,
        )

    def _keyboard_loop(self):
        if not sys.stdin.isatty():
            self.get_logger().info("Non-interactive stdin detected; keyboard listener disabled.")
            return
        import readchar

        self._print_help()
        while rclpy.ok():
            try:
                ch = readchar.readkey()
            except Exception:
                break

            if ch in ("q", "\x03"):
                rclpy.shutdown()
                break
            elif ch in ("1", "2", "3", "4", "5", "6"):
                idx = int(ch) - 1
                if idx < self.num_arm_joints:
                    with self.lock:
                        self.selected_joint = idx
                    print(f"Selected joint {ch}: {self.joint_names[idx]}", flush=True)
            elif ch in ("w", "+", "="):
                self.jog_joint(self.selected_joint, self.step_size)
            elif ch in ("s", "-"):
                self.jog_joint(self.selected_joint, -self.step_size)
            elif ch == "o":
                with self.lock:
                    self.gripper_pos = max(0.0, self.gripper_pos - 0.1)
            elif ch == "c":
                with self.lock:
                    self.gripper_pos = min(self.gripper_max, self.gripper_pos + 0.1)
            elif ch == "[":
                with self.lock:
                    self.step_size = max(0.01, self.step_size * 0.5)
                print(f"Step size: {self.step_size:.3f} rad", flush=True)
            elif ch == "]":
                with self.lock:
                    self.step_size = min(0.5, self.step_size * 2.0)
                print(f"Step size: {self.step_size:.3f} rad", flush=True)
            elif ch == "p":
                with self.lock:
                    self.sweep_active = not self.sweep_active
                print(f"Sinusoidal sweep: {'ON' if self.sweep_active else 'OFF'}", flush=True)
            elif ch == "0":
                self.reset_home()
                print("Reset simulated leader to zero pose.", flush=True)
            elif ch == "i":
                with self.lock:
                    pos_str = ", ".join(f"{n}:{v:.3f}" for n, v in zip(self.joint_names, self.arm_pos))
                    tq_str = (
                        ", ".join(f"{v:.3f}" for v in self.latest_torques)
                        if self.latest_torques is not None
                        else "N/A"
                    )
                print(f"Pos [{pos_str}] | Gripper: {self.gripper_pos:.2f} | Torques: [{tq_str}]", flush=True)


def main(args=None):
    parser = argparse.ArgumentParser(description="Interactive simulated FACTR leader controller")
    parser.add_argument("--config", default="vx300s.yaml", help="FACTR config YAML (e.g. vx300s.yaml, ur5e.yaml)")
    parser.add_argument("--sweep", action="store_true", help="Start with sinusoidal sweep active")
    parsed, remaining = parser.parse_known_args()

    rclpy.init(args=remaining)
    node = FACTRSimLeader(config_file=parsed.config, interactive=not parsed.sweep)
    if parsed.sweep:
        node.sweep_active = True
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
