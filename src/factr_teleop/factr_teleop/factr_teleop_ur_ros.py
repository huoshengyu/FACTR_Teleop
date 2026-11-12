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
#!/usr/bin/env python3
"""
FACTR Teleop subclass for UR5e using ROS 2 topics.

- Subscribes to follower joint states (default: /joint_states)
- Publishes follower joint position commands as sensor_msgs/JointState to a configurable topic
- Reads follower joint efforts (if available) for torque feedback
- Optional gripper feedback topic
"""

import time
import numpy as np

import rclpy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from factr_teleop.factr_teleop import FACTRTeleop


class FACTRTeleopUR5eROS2(FACTRTeleop):
    def __init__(self):
        super().__init__()
        self.get_logger().info("FACTR UR5e Teleoperation initialized successfully.")

    def set_up_communication(self):
        # optional params from YAML under a `communication` section (defaults provided)
        comm_cfg = self.config.get("communication", {})
        self.follower_joint_state_topic = comm_cfg.get("follower_joint_state_topic", "/joint_states")
        self.follower_command_topic = comm_cfg.get("follower_command_topic", "/ur5e/joint_commands")
        self.forward_pos_cmd_topic = comm_cfg.get("forward_pos_cmd_topic", "/forward_position_controller/commands")
        self.follower_gripper_state_topic = comm_cfg.get("follower_gripper_state_topic", None)
        self.collision_info_topic = comm_cfg.get("collision_info_topic", "collision/torques")
        # list of follower joint names expected by the follower controller (optional)
        self.follower_joint_names = self.config.get("arm_teleop", {}).get("follower_joint_names", [])
        # gripper mapping/gain
        self.gripper_feedback_gain = self.config["controller"]["gripper_feedback"].get("gain", 1.0) \
            if "gripper_feedback" in self.config["controller"] else 1.0
        coll_cfg = self.config["controller"].get("collision_avoidance", {})
        self.collision_avoidance_gain = float(coll_cfg.get("gain", 1.0))
        self.collision_avoidance_max_torque = float(coll_cfg.get("max_torque", 10.0))

        # storage for last messages
        self._follower_joint_state_msg = None
        self._follower_gripper_msg = None
        self._collision_info_msg = None
        # Subscriber to follower joint_states
        self.follower_joint_state_sub = self.create_subscription(
            JointState,
            self.follower_joint_state_topic,
            self._follower_joint_state_callback,
            10,
        )

        # Publisher of joint position commands (JointState used as a simple container)
        self.follower_cmd_pub = self.create_publisher(
            JointState,
            self.follower_command_topic,
            10,
        )

        # Publisher for ros2_control forward_position_controller
        self.forward_pos_cmd_pub = self.create_publisher(
            Float64MultiArray,
            self.forward_pos_cmd_topic,
            10,
        )

        # Optional gripper subscriber
        if self.follower_gripper_state_topic:
            self.follower_gripper_sub = self.create_subscription(
                JointState,
                self.follower_gripper_state_topic,
                self._follower_gripper_callback,
                10,
            )

        # Optional collision info subscriber
        if self.collision_info_topic:
            self.collision_info_sub = self.create_subscription(
                JointState,
                self.collision_info_topic,
                self._collision_info_callback,
                10,
            )

        # If torque feedback is enabled, wait until joint_states arrives (non-blocking in mock mode)
        if self.enable_torque_feedback and not getattr(self, 'use_mock_hardware', False):
            t0 = time.time()
            while self._follower_joint_state_msg is None:
                if time.time() - t0 > 3.0:
                    self.get_logger().warning(
                        f"Waiting for follower joint_states on {self.follower_joint_state_topic}..."
                    )
                    break
                rclpy.spin_once(self, timeout_sec=0.05)

    def _follower_joint_state_callback(self, msg: JointState):
        # store the latest follower joint_states
        self._follower_joint_state_msg = msg

    def _follower_gripper_callback(self, msg: JointState):
        self._follower_gripper_msg = msg

    def _collision_info_callback(self, msg: JointState):
        self._collision_info_msg = msg

    def get_leader_arm_external_joint_torque(self):
        """
        Return a numpy array (num_arm_joints,) of the follower's joint efforts (torques).
        If efforts are not present, return zeros.
        """
        if self._follower_joint_state_msg is None:
            return np.zeros(self.num_arm_joints)

        efforts = list(self._follower_joint_state_msg.effort) if self._follower_joint_state_msg.effort else []
        # Map or slice efforts to expected number of arm joints
        if len(efforts) >= self.num_arm_joints:
            ext_torque = np.array(efforts[: self.num_arm_joints], dtype=float)
        else:
            # pad with zeros if fewer entries
            padded = efforts + [0.0] * (self.num_arm_joints - len(efforts))
            ext_torque = np.array(padded, dtype=float)
        # Re-publish follower efforts for logging/collection as JointState if needed
        return ext_torque

    def get_leader_gripper_feedback(self):
        """
        If a follower gripper topic was provided, return its primary measurement (position or effort).
        Otherwise, try to extract from follower joint_states (assuming last joint is gripper).
        """
        if self._follower_gripper_msg is not None:
            # prefer position if present, else effort, else zero
            if self._follower_gripper_msg.position:
                return float(self._follower_gripper_msg.position[0])
            if self._follower_gripper_msg.effort:
                return float(self._follower_gripper_msg.effort[0])
            return 0.0

        # fallback: try using follower joint_states last element
        if self._follower_joint_state_msg is not None and self._follower_joint_state_msg.position:
            if len(self._follower_joint_state_msg.position) > self.num_arm_joints:
                return float(self._follower_joint_state_msg.position[self.num_arm_joints])
        return 0.0

    def gripper_feedback(self, leader_gripper_pos, leader_gripper_vel, gripper_feedback):
        """
        Simple mapping from follower gripper feedback to leader gripper torque.
        Matches the behavior of the Franka example: torque_gripper = -gripper_feedback / gain
        """
        if self.gripper_feedback_gain == 0:
            return 0.0
        torque_gripper = -1.0 * gripper_feedback / self.gripper_feedback_gain
        return float(torque_gripper)
    
    def get_collision_info(self):
        """
        Return structured collision torques from the follower.
        """
        if self._collision_info_msg is not None:
            msg = self._collision_info_msg
            if msg.effort:
                if self.follower_joint_names and msg.name:
                    torque_dict = {n: e for n, e in zip(msg.name, msg.effort)}
                    torques = np.array([torque_dict.get(n, 0.0) for n in self.follower_joint_names[:self.num_arm_joints]], dtype=float)
                else:
                    eff = list(msg.effort)
                    padded = eff + [0.0] * max(0, self.num_arm_joints - len(eff))
                    torques = np.array(padded[:self.num_arm_joints], dtype=float)
                return {'torques': torques, 'available': True}
        return None

    def collision_avoidance(self, arm_joint_pos, arm_joint_vel, collision_info):
        """
        Computes resistive joint torques for the leader arm based on collision proximity torques.
        
        Scales collision torques such that the leader-follower controller provides resistance
        against movement toward collision, but does NOT constantly push the controller
        position away from obstacles when at rest.
        """
        if not collision_info or not collision_info.get('available', False):
            return np.zeros(self.num_arm_joints)

        collision_torques = collision_info.get('torques', np.zeros(self.num_arm_joints))
        tau_collision = np.zeros(self.num_arm_joints)

        for i in range(min(len(collision_torques), self.num_arm_joints)):
            tau_c = collision_torques[i]
            if abs(tau_c) > 1e-4:
                # Proximity torque tau_c points in the repulsive direction (away from collision)
                tau_dir = np.sign(tau_c)
                # Joint velocity component toward collision (opposing tau_c)
                vel_toward_collision = max(0.0, -arm_joint_vel[i] * tau_dir)
                
                # Resistive force feedback: proportional to velocity towards collision and proximity torque magnitude
                # When velocity is 0 (at rest), resistive torque is 0 (no pushback when stationary).
                # When velocity is away from collision, resistive torque is 0 (free to pull away).
                resistive_torque = self.collision_avoidance_gain * vel_toward_collision * tau_c
                tau_collision[i] = np.clip(resistive_torque, -self.collision_avoidance_max_torque, self.collision_avoidance_max_torque)

        return tau_collision

    def update_communication(self, leader_arm_pos, leader_gripper_pos):
        """
        Publish leader_arm_pos as a JointState message to follower_command_topic.
        Note: many ros2_control controllers expect different message types (e.g. JointTrajectory or controller-specific).
        If your UR5e controller does not accept JointState as command, write a small adapter node that converts
        this JointState -> trajectory/action/controller command.
        """
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        # If follower_joint_names defined in YAML use them, otherwise leave empty
        if self.follower_joint_names and len(self.follower_joint_names) >= len(leader_arm_pos):
            msg.name = self.follower_joint_names[: len(leader_arm_pos)]
        else:
            # leave names empty or fill with placeholders if you prefer
            msg.name = []

        # position expects list of floats
        msg.position = list(map(float, leader_arm_pos))
        # Publish arm command
        self.follower_cmd_pub.publish(msg)

        # Publish command for ros2_control forward_position_controller
        cmd_msg = Float64MultiArray()
        cmd_msg.data = list(map(float, leader_arm_pos))
        self.forward_pos_cmd_pub.publish(cmd_msg)

        # publish gripper as a separate JointState (single-element) if follower expects it on same topic:
        if self.config.get("communication", {}).get("publish_gripper_on_command_topic", False):
            gmsg = JointState()
            gmsg.header.stamp = self.get_clock().now().to_msg()
            gmsg.position = [float(leader_gripper_pos)]
            self.follower_cmd_pub.publish(gmsg)


def main(args=None):
    rclpy.init(args=args)
    node = FACTRTeleopUR5eROS2()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        node.get_logger().info("Shutdown signal received. Shutting down...")
    finally:
        node.shut_down()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()