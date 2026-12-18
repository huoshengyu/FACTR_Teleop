#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# Morpheus2 Fork of FACTR Teleop
# Copyright (C) 2026 Brian Huo

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
# ---------------------------------------------------------------------------
"""
FACTR Teleop subclass for UR5e / VX300s using ROS 2 topics.

- Subscribes to follower joint states (default: joint_states)
- Gates and smoothly ramps commands to match live follower joint_states at startup
- Publishes follower joint position commands to JointState and forward_position_controller/commands
- Bridges normalized leader gripper commands to GripperActionController (gripper_command)
- Supports effort or position-error leader gripper feedback and collision proximity resistance
"""

import math
import os
import time
import numpy as np
import pinocchio as pin

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import WrenchStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from factr_teleop.factr_teleop import FACTRTeleop


class FACTRTeleopUR5eROS2(FACTRTeleop):
    def __init__(self):
        super().__init__()
        self.get_logger().info("FACTR UR5e Teleoperation initialized successfully.")

    def set_up_communication(self):
        comm_cfg = self.config.get("communication", {})
        self.follower_joint_state_topic = comm_cfg.get("follower_joint_state_topic", "joint_states")
        self.follower_command_topic = comm_cfg.get("follower_command_topic", "joint_commands")
        self.forward_pos_cmd_topic = comm_cfg.get("forward_pos_cmd_topic", "forward_position_controller/commands")
        self.leader_joint_state_topic = comm_cfg.get("leader_joint_state_topic", "leader/joint_states")
        self.leader_torque_topic = comm_cfg.get("leader_torque_topic", "leader/feedback_torques")
        self.follower_gripper_state_topic = comm_cfg.get("follower_gripper_state_topic", None)
        self.follower_gripper_command_topic = comm_cfg.get("follower_gripper_command_topic", "gripper_command")
        self.collision_info_topic = comm_cfg.get("collision_info_topic", "collision/torques")
        self.ft_sensor_topic = comm_cfg.get("ft_sensor_topic", "ft_data")
        self.follower_joint_names = self.config.get("arm_teleop", {}).get("follower_joint_names", [])

        tf_cfg = self.config["controller"].get("torque_feedback", {})
        self.torque_feedback_source = str(
            self.declare_parameter("torque_feedback_source", str(tf_cfg.get("source", "joint_states")))
            .get_parameter_value()
            .string_value
        )
        if self.torque_feedback_source not in {"joint_states", "joint_states_tare", "ft_sensor"}:
            raise ValueError(
                f"Unsupported torque_feedback_source '{self.torque_feedback_source}'; "
                "expected 'joint_states', 'joint_states_tare', or 'ft_sensor'."
            )
        self.torque_feedback_tare_samples = int(
            self.declare_parameter(
                "torque_feedback_tare_samples", int(tf_cfg.get("tare_samples", 20))
            )
            .get_parameter_value()
            .integer_value
        )
        self.ft_wrench_ema_beta = float(tf_cfg.get("ft_wrench_ema_beta", 0.85))
        self._effort_tare = None
        self._effort_tare_acc = []
        self._ft_wrench_tare = None
        self._ft_wrench_tare_acc = []
        self._ft_wrench_filtered = None

        # Live follower startup alignment & smooth ramp-in (default bypassed in mock mode unless overridden)
        default_match = (
            False
            if getattr(self, "use_mock_hardware", False)
            else bool(comm_cfg.get("require_follower_match", False))
        )
        self.require_follower_match = (
            self.declare_parameter("require_follower_match", default_match)
            .get_parameter_value()
            .bool_value
        )
        self.follower_match_tolerance = float(
            self.declare_parameter(
                "follower_match_tolerance",
                float(comm_cfg.get("follower_match_tolerance", math.pi / 6.0)),
            )
            .get_parameter_value()
            .double_value
        )
        self.startup_ramp_duration_s = float(
            self.declare_parameter(
                "startup_ramp_duration_s",
                float(comm_cfg.get("startup_ramp_duration_s", 1.0)),
            )
            .get_parameter_value()
            .double_value
        )
        self._follower_matched = False
        self._ramp_start_ns = None
        self._ramp_start_pos = None

        # Gripper command bridging & feedback configuration
        self.publish_gripper_command = bool(comm_cfg.get("publish_gripper_command", False))
        self.gripper_command_rate_hz = float(comm_cfg.get("gripper_command_rate_hz", 20.0))
        self.gripper_command_deadband = float(comm_cfg.get("gripper_command_deadband", 0.02))
        self.gripper_invert = bool(comm_cfg.get("gripper_invert", False))
        self.follower_gripper_joint_names = list(
            comm_cfg.get("follower_gripper_joint_names", ["robotiq_85_left_knuckle_joint", "finger_width"])
        )
        self.follower_gripper_ranges = dict(
            comm_cfg.get(
                "follower_gripper_ranges",
                {
                    "robotiq_85_left_knuckle_joint": [0.0, 0.786],
                    "finger_width": [0.11, 0.0],
                },
            )
        )
        self._last_gripper_cmd_ns = None
        self._last_gripper_cmd_pos = None

        grip_fb_cfg = self.config["controller"].get("gripper_feedback", {})
        self.gripper_feedback_gain = float(grip_fb_cfg.get("gain", 1.0))
        self.gripper_feedback_mode = str(grip_fb_cfg.get("mode", "effort"))
        self.gripper_feedback_kp = float(grip_fb_cfg.get("kp", 1.0))
        self.gripper_feedback_kd = float(grip_fb_cfg.get("kd", 0.05))
        self.gripper_feedback_deadband = float(grip_fb_cfg.get("deadband", 0.02))

        coll_cfg = self.config["controller"].get("collision_avoidance", {})
        self.collision_avoidance_gain = float(coll_cfg.get("gain", 1.0))
        self.collision_avoidance_static_gain = float(coll_cfg.get("static_gain", 0.0))
        self.collision_avoidance_max_torque = float(coll_cfg.get("max_torque", 10.0))

        # Follower kinematics model for exact ft_sensor frame Jacobian
        arm_cfg = self.config.get("arm_teleop", {})
        self.follower_urdf_path = str(
            self.declare_parameter("follower_urdf", str(arm_cfg.get("follower_urdf", "")))
            .get_parameter_value()
            .string_value
        )
        self.ft_sensor_frame = str(
            self.declare_parameter(
                "ft_sensor_frame",
                str(comm_cfg.get("ft_sensor_frame", arm_cfg.get("ft_sensor_frame", "tool0"))),
            )
            .get_parameter_value()
            .string_value
        )
        self.robot_description_topic = str(
            comm_cfg.get("robot_description_topic", "robot_description")
        )
        self.follower_pin_model = None
        self.follower_pin_data = None
        self.follower_pin_joint_pairs = []
        self.follower_ft_frame_id = None
        self._warned_missing_follower_model = False
        if self.follower_urdf_path:
            self._load_follower_model_from_file(self.follower_urdf_path)

        # Storage for latest incoming messages and staleness timestamps
        self.feedback_timeout_s = float(
            self.declare_parameter(
                "feedback_timeout_s",
                float(comm_cfg.get("feedback_timeout_s", 0.5)),
            )
            .get_parameter_value()
            .double_value
        )
        self._follower_joint_state_msg = None
        self._latest_follower_arm_msg = None
        self._latest_follower_arm_stamp = None
        self._latest_follower_gripper_state_msg = None
        self._follower_gripper_msg = None
        self._collision_info_msg = None
        self._collision_info_stamp = None
        self._ft_wrench_stamp = None
        self._last_sim_leader_stamp = None

        self.follower_joint_state_sub = self.create_subscription(
            JointState,
            self.follower_joint_state_topic,
            self._follower_joint_state_callback,
            10,
        )

        self.follower_cmd_pub = self.create_publisher(
            JointState,
            self.follower_command_topic,
            10,
        )

        self.forward_pos_cmd_pub = self.create_publisher(
            Float64MultiArray,
            self.forward_pos_cmd_topic,
            10,
        )

        self.gripper_cmd_pub = self.create_publisher(
            JointState,
            self.follower_gripper_command_topic,
            10,
        )

        self.leader_torque_pub = self.create_publisher(
            JointState,
            self.leader_torque_topic,
            10,
        )

        # In mock hardware mode, allow external JointState messages to drive the simulated leader
        if getattr(self, "use_mock_hardware", False):
            self.sim_leader_sub = self.create_subscription(
                JointState,
                self.leader_joint_state_topic,
                self._sim_leader_joint_state_callback,
                10,
            )
            self.get_logger().info(
                f"Simulated FACTR leader listening on '{self.leader_joint_state_topic}' "
                f"(torques published on '{self.leader_torque_topic}')"
            )

        if self.follower_gripper_state_topic:
            self.follower_gripper_sub = self.create_subscription(
                JointState,
                self.follower_gripper_state_topic,
                self._follower_gripper_callback,
                10,
            )

        if self.collision_info_topic:
            self.collision_info_sub = self.create_subscription(
                JointState,
                self.collision_info_topic,
                self._collision_info_callback,
                10,
            )

        if self.torque_feedback_source == "ft_sensor" and self.ft_sensor_topic:
            self.ft_sensor_sub = self.create_subscription(
                WrenchStamped,
                self.ft_sensor_topic,
                self._ft_sensor_callback,
                10,
            )

        if self.robot_description_topic:
            desc_qos = QoSProfile(
                depth=1,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                reliability=ReliabilityPolicy.RELIABLE,
            )
            self.robot_description_sub = self.create_subscription(
                String,
                self.robot_description_topic,
                self._robot_description_callback,
                desc_qos,
            )

        if self.enable_torque_feedback and not getattr(self, "use_mock_hardware", False):
            t0 = time.time()
            while self._follower_joint_state_msg is None:
                if time.time() - t0 > 3.0:
                    self.get_logger().warning(
                        f"Waiting for follower joint_states on {self.follower_joint_state_topic}..."
                    )
                    break
                rclpy.spin_once(self, timeout_sec=0.05)

    def _configure_follower_pin_model(self, model) -> bool:
        """Map follower arm joint indices and F/T frame ID on a Pinocchio model."""
        joint_pairs = []
        target_names = (
            list(self.follower_joint_names[: self.num_arm_joints])
            if self.follower_joint_names
            else []
        )
        if target_names:
            model_names = list(model.names)
            for target in target_names:
                matched_jid = None
                for jid in range(1, len(model_names)):
                    jname = model_names[jid]
                    if jname == target or jname.endswith(target):
                        if model.joints[jid].nv == 1 and model.joints[jid].nq == 1:
                            matched_jid = jid
                            break
                if matched_jid is None:
                    return False
                joint_pairs.append((model.joints[matched_jid].idx_q, model.joints[matched_jid].idx_v))
        else:
            for jid in range(1, model.njoints):
                if model.joints[jid].nv == 1 and model.joints[jid].nq == 1:
                    joint_pairs.append((model.joints[jid].idx_q, model.joints[jid].idx_v))
                if len(joint_pairs) == self.num_arm_joints:
                    break
            if len(joint_pairs) != self.num_arm_joints:
                return False

        frame_id = None
        candidates = [
            self.ft_sensor_frame,
            "tool0_controller",
            "ft_sensor",
            "tool0",
            "wrist_3_link",
            "ee_gripper_link",
        ]
        for cand in candidates:
            if not cand:
                continue
            for fid, frame in enumerate(model.frames):
                if frame.name == cand or frame.name.endswith(f"/{cand}") or frame.name.endswith(cand):
                    frame_id = fid
                    break
            if frame_id is not None:
                break
        if frame_id is None and model.nframes > 0:
            frame_id = model.nframes - 1

        self.follower_pin_model = model
        self.follower_pin_data = model.createData()
        self.follower_pin_joint_pairs = joint_pairs
        self.follower_ft_frame_id = frame_id
        self._warned_missing_follower_model = False
        self.get_logger().info(
            f"Loaded follower Pinocchio model ({model.njoints - 1} joints) for F/T Jacobian on "
            f"frame '{model.frames[frame_id].name if frame_id is not None else 'root'}'."
        )
        return True

    def _load_follower_model_from_file(self, urdf_path: str) -> bool:
        if not urdf_path or not os.path.isfile(urdf_path):
            return False
        try:
            model = pin.buildModelFromUrdf(urdf_path)
            return self._configure_follower_pin_model(model)
        except Exception as exc:
            self.get_logger().warning(f"Failed to load follower URDF '{urdf_path}': {exc}")
            return False

    def _robot_description_callback(self, msg: String):
        if not msg.data or self.follower_pin_model is not None:
            return
        try:
            model = pin.buildModelFromXML(msg.data)
            self._configure_follower_pin_model(model)
        except Exception as exc:
            self.get_logger().warning(
                f"Failed to parse follower model from '{self.robot_description_topic}': {exc}",
                throttle_duration_sec=5.0,
            )

    @staticmethod
    def _find_joint_index(msg_names, target_name: str):
        for idx, name in enumerate(msg_names):
            if name == target_name or name.endswith(target_name):
                return idx
        return None

    @staticmethod
    def _update_tare(acc, raw_vec: np.ndarray, num_samples: int):
        """Accumulate initial finite samples and return their mean once num_samples is reached."""
        target = max(int(num_samples), 1)
        acc.append(raw_vec.copy())
        if len(acc) < target:
            return None
        return np.mean(acc, axis=0)

    def reset_torque_tare(self):
        """Reset startup tare baselines for effort and F/T sensor feedback."""
        self._effort_tare = None
        self._effort_tare_acc.clear()
        self._ft_wrench_tare = None
        self._ft_wrench_tare_acc.clear()
        self._ft_wrench_filtered = None

    def _follower_joint_state_callback(self, msg: JointState):
        self._follower_joint_state_msg = msg
        has_arm = self._extract_arm_positions(msg) is not None
        if has_arm:
            self._latest_follower_arm_msg = msg
            self._latest_follower_arm_stamp = time.monotonic()
            if (
                self.torque_feedback_source == "joint_states_tare"
                and self._effort_tare is None
                and msg.effort
            ):
                efforts = self._extract_arm_efforts(msg)
                if np.any(np.isfinite(msg.effort)):
                    self._effort_tare = self._update_tare(
                        self._effort_tare_acc, efforts, self.torque_feedback_tare_samples
                    )
        if msg.name and any(
            self._find_joint_index(msg.name, gname) is not None
            for gname in self.follower_gripper_joint_names
        ):
            self._latest_follower_gripper_state_msg = msg

    def _ft_sensor_callback(self, msg: WrenchStamped):
        raw = np.array(
            [
                msg.wrench.force.x,
                msg.wrench.force.y,
                msg.wrench.force.z,
                msg.wrench.torque.x,
                msg.wrench.torque.y,
                msg.wrench.torque.z,
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(raw)):
            return
        if self._ft_wrench_tare is None:
            self._ft_wrench_tare = self._update_tare(
                self._ft_wrench_tare_acc, raw, self.torque_feedback_tare_samples
            )
            if self._ft_wrench_tare is None:
                return
        net_wrench = raw - self._ft_wrench_tare
        self._ft_wrench_stamp = time.monotonic()
        if self._ft_wrench_filtered is None:
            self._ft_wrench_filtered = net_wrench
        else:
            beta = float(np.clip(self.ft_wrench_ema_beta, 0.0, 0.999))
            self._ft_wrench_filtered = beta * self._ft_wrench_filtered + (1.0 - beta) * net_wrench

    def _follower_gripper_callback(self, msg: JointState):
        self._follower_gripper_msg = msg

    def _collision_info_callback(self, msg: JointState):
        self._collision_info_msg = msg
        self._collision_info_stamp = time.monotonic()

    def _extract_arm_positions(self, msg: JointState):
        """Return (num_arm_joints,) follower positions if all arm joints are present, else None."""
        if msg is None or not msg.position:
            return None
        if self.follower_joint_names and msg.name:
            mapped = []
            for jname in self.follower_joint_names[: self.num_arm_joints]:
                idx = self._find_joint_index(msg.name, jname)
                if idx is None or idx >= len(msg.position):
                    return None
                val = float(msg.position[idx])
                if not np.isfinite(val):
                    return None
                mapped.append(val)
            return np.array(mapped, dtype=float)
        if not msg.name and len(msg.position) >= self.num_arm_joints:
            vals = [float(v) for v in msg.position[: self.num_arm_joints]]
            if all(np.isfinite(vals)):
                return np.array(vals, dtype=float)
        return None

    def _map_joint_values(self, names, values, default_values):
        """Map JointState array values by follower_joint_names (supporting suffix match) or position order."""
        if not values:
            return np.array(default_values, dtype=float)
        if self.follower_joint_names and names:
            mapped = []
            matched_any = False
            for jname in self.follower_joint_names[: self.num_arm_joints]:
                idx = self._find_joint_index(names, jname)
                if idx is not None and idx < len(values):
                    mapped.append(float(values[idx]))
                    matched_any = True
                else:
                    mapped.append(default_values[len(mapped)])
            if matched_any:
                return np.array(mapped, dtype=float)
        out = np.array(default_values, dtype=float)
        count = min(len(values), self.num_arm_joints)
        out[:count] = [float(v) for v in values[:count]]
        return out

    def _sim_leader_joint_state_callback(self, msg: JointState):
        """Update FakeDynamixelDriver joint positions & velocities from an incoming JointState."""
        if not getattr(self, "use_mock_hardware", False) or not hasattr(self, "driver"):
            return

        curr_arm_pos, curr_arm_vel, curr_grip_pos, curr_grip_vel = self.get_leader_joint_states()
        target_arm_pos = self._map_joint_values(msg.name, msg.position, curr_arm_pos)

        target_grip_pos = curr_grip_pos
        matched_grip_idx = None
        if msg.name:
            for gname in ("gripper", "left_finger", "finger_joint"):
                matched_grip_idx = self._find_joint_index(msg.name, gname)
                if matched_grip_idx is not None:
                    break
        if msg.position:
            if matched_grip_idx is not None and matched_grip_idx < len(msg.position):
                target_grip_pos = float(msg.position[matched_grip_idx])
            elif len(msg.position) > self.num_arm_joints:
                target_grip_pos = float(msg.position[self.num_arm_joints])

        now_sec = self.get_clock().now().nanoseconds * 1e-9
        if msg.velocity:
            target_arm_vel = self._map_joint_values(msg.name, msg.velocity, curr_arm_vel)
            if matched_grip_idx is not None and matched_grip_idx < len(msg.velocity):
                target_grip_vel = float(msg.velocity[matched_grip_idx])
            elif not msg.name and len(msg.velocity) > self.num_arm_joints:
                target_grip_vel = float(msg.velocity[self.num_arm_joints])
            elif len(msg.velocity) > self.num_arm_joints and matched_grip_idx is None:
                target_grip_vel = float(msg.velocity[self.num_arm_joints])
            else:
                target_grip_vel = 0.0
        elif self._last_sim_leader_stamp is not None and (now_sec - self._last_sim_leader_stamp) > 1e-4:
            dt = now_sec - self._last_sim_leader_stamp
            target_arm_vel = (target_arm_pos - curr_arm_pos) / dt
            target_grip_vel = (target_grip_pos - curr_grip_pos) / dt
        else:
            target_arm_vel = np.zeros(self.num_arm_joints, dtype=float)
            target_grip_vel = 0.0
        self._last_sim_leader_stamp = now_sec

        desired_full_pos = np.append(target_arm_pos, target_grip_pos)
        desired_full_vel = np.append(target_arm_vel, target_grip_vel)
        raw_pos = desired_full_pos * self.joint_signs + self.joint_offsets
        raw_vel = desired_full_vel * self.joint_signs

        self.driver.set_joints(raw_pos)
        self.driver._velocities = raw_vel

    def set_leader_joint_torque(self, arm_torque, gripper_torque):
        super().set_leader_joint_torque(arm_torque, gripper_torque)
        if hasattr(self, "leader_torque_pub") and rclpy.ok():
            tmsg = JointState()
            tmsg.header.stamp = self.get_clock().now().to_msg()
            if self.follower_joint_names and len(self.follower_joint_names) >= self.num_arm_joints:
                tmsg.name = list(self.follower_joint_names[: self.num_arm_joints]) + ["gripper"]
            else:
                tmsg.name = [f"joint_{i+1}" for i in range(self.num_arm_joints)] + ["gripper"]
            tmsg.effort = [float(v) for v in arm_torque] + [float(gripper_torque)]
            self.leader_torque_pub.publish(tmsg)

    def _extract_arm_efforts(self, msg: JointState) -> np.ndarray:
        """Map or slice JointState.effort values to (num_arm_joints,) ordered for the leader."""
        efforts = [float(v) if np.isfinite(v) else 0.0 for v in msg.effort] if msg.effort else []
        if not efforts:
            return np.zeros(self.num_arm_joints, dtype=float)
        if self.follower_joint_names and msg.name:
            mapped = []
            matched_any = False
            for jname in self.follower_joint_names[: self.num_arm_joints]:
                idx = self._find_joint_index(msg.name, jname)
                if idx is not None and idx < len(efforts):
                    mapped.append(efforts[idx])
                    matched_any = True
                else:
                    mapped.append(0.0)
            if matched_any:
                return np.array(mapped, dtype=float)
        if len(efforts) >= self.num_arm_joints:
            return np.array(efforts[: self.num_arm_joints], dtype=float)
        padded = efforts + [0.0] * (self.num_arm_joints - len(efforts))
        return np.array(padded, dtype=float)

    def _is_stale(self, stamp) -> bool:
        return (
            stamp is not None
            and self.feedback_timeout_s > 0.0
            and (time.monotonic() - stamp) > self.feedback_timeout_s
        )

    def get_leader_arm_external_joint_torque(self):
        if self.torque_feedback_source == "ft_sensor":
            if self._ft_wrench_filtered is None or self._is_stale(self._ft_wrench_stamp):
                return np.zeros(self.num_arm_joints)
            arm_msg = self._latest_follower_arm_msg or self._follower_joint_state_msg
            q_arm = self._extract_arm_positions(arm_msg)
            if q_arm is None:
                q_arm, _, _, _ = self.get_leader_joint_states()
            if self.follower_pin_model is not None and self.follower_ft_frame_id is not None:
                q_full = pin.neutral(self.follower_pin_model)
                for idx, (idx_q, _idx_v) in enumerate(self.follower_pin_joint_pairs):
                    if idx < len(q_arm):
                        q_full[idx_q] = float(q_arm[idx])
                pin.computeJointJacobians(self.follower_pin_model, self.follower_pin_data, q_full)
                pin.updateFramePlacements(self.follower_pin_model, self.follower_pin_data)
                J_full = pin.getFrameJacobian(
                    self.follower_pin_model,
                    self.follower_pin_data,
                    self.follower_ft_frame_id,
                    pin.LOCAL,
                )
                vel_cols = [idx_v for _idx_q, idx_v in self.follower_pin_joint_pairs]
                J_arm = J_full[:, vel_cols]
                return np.asarray(J_arm.T @ self._ft_wrench_filtered, dtype=float)
            if not self._warned_missing_follower_model:
                self._warned_missing_follower_model = True
                self.get_logger().warning(
                    "Follower URDF model unavailable; falling back to leader model for F/T Jacobian "
                    f"until '{self.robot_description_topic}' or 'follower_urdf' is provided."
                )
            J = pin.computeJointJacobian(self.pin_model, self.pin_data, q_arm, self.num_arm_joints)
            return np.asarray(J.T @ self._ft_wrench_filtered, dtype=float)

        if self._is_stale(self._latest_follower_arm_stamp):
            return np.zeros(self.num_arm_joints)
        msg = self._latest_follower_arm_msg or self._follower_joint_state_msg
        if msg is None:
            return np.zeros(self.num_arm_joints)
        efforts = self._extract_arm_efforts(msg)
        if self.torque_feedback_source == "joint_states_tare":
            if self._effort_tare is None:
                return np.zeros(self.num_arm_joints)
            return efforts - self._effort_tare
        return efforts

    def _normalize_leader_gripper(self, leader_gripper_pos: float) -> float:
        if self.gripper_limit_max <= 0.0:
            norm = 0.0
        else:
            norm = float(np.clip(float(leader_gripper_pos) / self.gripper_limit_max, 0.0, 1.0))
        if self.gripper_invert:
            norm = 1.0 - norm
        return norm

    def get_leader_gripper_feedback(self):
        """
        Retrieve follower gripper state (name, position, effort) from follower_gripper_state_topic
        or name-matched follower joint_states.
        """
        if self._follower_gripper_msg is not None:
            msg = self._follower_gripper_msg
            gname = msg.name[0] if msg.name else None
            pos = float(msg.position[0]) if msg.position and np.isfinite(msg.position[0]) else None
            eff = float(msg.effort[0]) if msg.effort and np.isfinite(msg.effort[0]) else None
            if pos is not None or eff is not None:
                return {"name": gname, "position": pos, "effort": eff}

        msg = self._latest_follower_gripper_state_msg or self._follower_joint_state_msg
        if msg is not None:
            if msg.name:
                for gname in self.follower_gripper_joint_names:
                    idx = self._find_joint_index(msg.name, gname)
                    if idx is not None:
                        pos = (
                            float(msg.position[idx])
                            if idx < len(msg.position) and np.isfinite(msg.position[idx])
                            else None
                        )
                        eff = (
                            float(msg.effort[idx])
                            if idx < len(msg.effort) and np.isfinite(msg.effort[idx])
                            else None
                        )
                        if pos is not None or eff is not None:
                            return {"name": gname, "position": pos, "effort": eff}
            elif len(msg.position) > self.num_arm_joints:
                val = float(msg.position[self.num_arm_joints])
                eff = (
                    float(msg.effort[self.num_arm_joints])
                    if len(msg.effort) > self.num_arm_joints and np.isfinite(msg.effort[self.num_arm_joints])
                    else None
                )
                return {
                    "name": None,
                    "position": val if np.isfinite(val) else None,
                    "effort": eff,
                }
        return None

    def gripper_feedback(self, leader_gripper_pos, leader_gripper_vel, gripper_feedback):
        """
        Compute leader gripper torque via either position-error spring-damper or effort scaling.
        """
        if gripper_feedback is None:
            return 0.0

        if isinstance(gripper_feedback, (int, float, np.floating)):
            if self.gripper_feedback_gain == 0:
                return 0.0
            return float(-1.0 * float(gripper_feedback) / self.gripper_feedback_gain)

        if isinstance(gripper_feedback, dict):
            if self.gripper_feedback_mode == "effort":
                eff = gripper_feedback.get("effort")
                val = eff if (eff is not None and np.isfinite(eff)) else gripper_feedback.get("position")
                if val is None or not np.isfinite(val) or self.gripper_feedback_gain == 0:
                    return 0.0
                return float(-1.0 * float(val) / self.gripper_feedback_gain)

            # Position-error feedback: push leader trigger toward normalized follower gripper position
            f_pos = gripper_feedback.get("position")
            if f_pos is None or not np.isfinite(f_pos):
                return 0.0
            gname = gripper_feedback.get("name")
            range_vals = None
            if gname in self.follower_gripper_ranges:
                range_vals = self.follower_gripper_ranges[gname]
            elif isinstance(gname, str):
                for key, rng in self.follower_gripper_ranges.items():
                    if gname.endswith(key):
                        range_vals = rng
                        break
            open_pos, closed_pos = range_vals if range_vals is not None else [0.0, self.gripper_limit_max]
            span = float(closed_pos) - float(open_pos)
            if abs(span) < 1e-9:
                return 0.0
            follower_norm = float(np.clip((float(f_pos) - float(open_pos)) / span, 0.0, 1.0))
            leader_norm = self._normalize_leader_gripper(leader_gripper_pos)
            pos_error = follower_norm - leader_norm
            if self.gripper_invert:
                pos_error = -pos_error
            if abs(pos_error) <= self.gripper_feedback_deadband:
                pos_error = 0.0
            return float(self.gripper_feedback_kp * pos_error - self.gripper_feedback_kd * float(leader_gripper_vel))

        return 0.0

    def get_collision_info(self):
        if self._is_stale(self._collision_info_stamp):
            return None
        if self._collision_info_msg is not None and self._collision_info_msg.effort:
            return {"torques": self._extract_arm_efforts(self._collision_info_msg), "available": True}
        return None

    def collision_avoidance(self, arm_joint_pos, arm_joint_vel, collision_info):
        """
        Computes resistive joint torques for the leader arm based on collision proximity torques.
        """
        if not collision_info or not collision_info.get("available", False):
            return np.zeros(self.num_arm_joints)

        collision_torques = collision_info.get("torques", np.zeros(self.num_arm_joints))
        tau_collision = np.zeros(self.num_arm_joints)

        for i in range(min(len(collision_torques), self.num_arm_joints)):
            tau_c = collision_torques[i]
            if abs(tau_c) > 1e-4:
                tau_dir = np.sign(tau_c)
                vel_toward_collision = max(0.0, -arm_joint_vel[i] * tau_dir)
                resistive_torque = (
                    self.collision_avoidance_gain * vel_toward_collision
                    + self.collision_avoidance_static_gain
                ) * tau_c
                tau_collision[i] = np.clip(
                    resistive_torque,
                    -self.collision_avoidance_max_torque,
                    self.collision_avoidance_max_torque,
                )

        return tau_collision

    def _compute_arm_command(self, leader_arm_pos: np.ndarray):
        """Gate on live follower pose match and smoothly ramp startup commands."""
        if not self.require_follower_match:
            return leader_arm_pos

        arm_msg = self._latest_follower_arm_msg or self._follower_joint_state_msg
        follower_pos = self._extract_arm_positions(arm_msg)
        if follower_pos is None:
            self.get_logger().info(
                f"Waiting for follower arm joint_states on '{self.follower_joint_state_topic}'...",
                throttle_duration_sec=2.0,
            )
            return None

        now_ns = self.get_clock().now().nanoseconds
        if not self._follower_matched:
            err = float(np.linalg.norm(leader_arm_pos - follower_pos))
            if err > self.follower_match_tolerance:
                self.get_logger().info(
                    f"Align leader arm with follower joint_states before enabling motion "
                    f"(error={err:.3f} rad, tol={self.follower_match_tolerance:.3f} rad)",
                    throttle_duration_sec=1.0,
                )
                return None
            self._follower_matched = True
            self._ramp_start_ns = now_ns
            self._ramp_start_pos = follower_pos.copy()
            self.get_logger().info(
                f"Follower pose matched (error={err:.3f} rad); ramping commands over {self.startup_ramp_duration_s:.2f}s."
            )

        if self.startup_ramp_duration_s <= 0.0:
            alpha = 1.0
        else:
            elapsed_s = max(0.0, (now_ns - self._ramp_start_ns) * 1e-9)
            alpha = min(1.0, elapsed_s / self.startup_ramp_duration_s)
        return (1.0 - alpha) * self._ramp_start_pos + alpha * leader_arm_pos

    def update_communication(self, leader_arm_pos, leader_gripper_pos):
        cmd_arm_pos = self._compute_arm_command(np.asarray(leader_arm_pos, dtype=float))
        if cmd_arm_pos is None:
            return

        now_msg = self.get_clock().now().to_msg()
        msg = JointState()
        msg.header.stamp = now_msg
        if self.follower_joint_names and len(self.follower_joint_names) >= len(cmd_arm_pos):
            msg.name = self.follower_joint_names[: len(cmd_arm_pos)]
        else:
            msg.name = []
        msg.position = list(map(float, cmd_arm_pos))
        self.follower_cmd_pub.publish(msg)

        cmd_msg = Float64MultiArray()
        cmd_msg.data = list(map(float, cmd_arm_pos))
        self.forward_pos_cmd_pub.publish(cmd_msg)

        if self.config.get("communication", {}).get("publish_gripper_on_command_topic", False):
            gmsg = JointState()
            gmsg.header.stamp = now_msg
            gmsg.position = [float(leader_gripper_pos)]
            self.follower_cmd_pub.publish(gmsg)

        if self.publish_gripper_command:
            norm_gripper = self._normalize_leader_gripper(leader_gripper_pos)
            now_ns = self.get_clock().now().nanoseconds
            min_period_ns = 1e9 / self.gripper_command_rate_hz if self.gripper_command_rate_hz > 0.0 else 0.0
            rate_ok = self._last_gripper_cmd_ns is None or (now_ns - self._last_gripper_cmd_ns) >= min_period_ns
            change_ok = (
                self._last_gripper_cmd_pos is None
                or abs(norm_gripper - self._last_gripper_cmd_pos) >= self.gripper_command_deadband
            )
            if rate_ok and change_ok:
                grip_msg = JointState()
                grip_msg.header.stamp = now_msg
                grip_msg.name = ["gripper_joint"]
                grip_msg.position = [norm_gripper]
                self.gripper_cmd_pub.publish(grip_msg)
                self._last_gripper_cmd_ns = now_ns
                self._last_gripper_cmd_pos = norm_gripper


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = FACTRTeleopUR5eROS2()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        if node is not None:
            node.get_logger().info("Shutdown signal received. Shutting down...")
    finally:
        if node is not None:
            node.shut_down()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
