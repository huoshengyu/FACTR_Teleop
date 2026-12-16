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
#! /usr/bin/env python3

import threading
import time
import numpy as np
from pathlib import Path

import rclpy
from factr_teleop.factr_teleop import FACTRTeleop

import gello
from gello.dynamixel.driver import FakeDynamixelDriver
from gello.robots.sim_robot import MujocoRobotServer
MENAGERIE_ROOT: Path = (
    Path(gello.__file__).resolve().parent.parent / "third_party" / "mujoco_menagerie"
)

class FACTRTeleopSim(FACTRTeleop):
    """
    A simulation class for FACTR teleoperation.
    """

    _default_use_mock_hardware = True

    def __init__(self):
        self.server = None
        self.gripper_external_torque = 0.0
        super().__init__()

    def _prepare_dynamixel(self):
        """
        Instantiates driver for interfacing with Dynamixel servos.
        """
        self.servo_types = self.config["dynamixel"]["servo_types"]
        self.num_motors = len(self.servo_types)
        self.joint_signs = np.array(self.config["dynamixel"]["joint_signs"], dtype=float)
        assert self.num_motors == len(self.joint_signs), \
            "The number of motors and the number of joint signs must be the same"
        self.dynamixel_port = "/dev/serial/by-id/" + self.config["dynamixel"]["dynamixel_port"]

        joint_ids = list(range(1, self.num_motors + 1))
        self.driver = FakeDynamixelDriver(joint_ids)
        self.driver.set_torque_mode(False)
        # set operating mode to current mode
        self.driver.set_operating_mode(0)
        # enable torque
        self.driver.set_torque_mode(True)

    def set_up_communication(self):
        host = "127.0.0.1"
        port = 6001
        robot = "sim_ur"
        print("Launching nodes with robot type %s" % (robot))
        xml = MENAGERIE_ROOT / "universal_robots_ur5e" / "ur5e.xml"
        gripper_xml = MENAGERIE_ROOT / "robotiq_2f85" / "2f85.xml"
        self.server = MujocoRobotServer(
            xml_path=xml, gripper_xml_path=gripper_xml, port=port, host=host, robot=robot
        )
        self._server_thread = threading.Thread(target=self.server.serve, daemon=True)
        self._server_thread.start()
        
    def get_leader_gripper_feedback(self):
        return self.gripper_external_torque
    
    def gripper_feedback(self, leader_gripper_pos, leader_gripper_vel, gripper_feedback):
        torque_gripper = -1.0*gripper_feedback / self.gripper_feedback_gain
        return torque_gripper
    
    def get_leader_arm_external_joint_torque(self):
        external_torque = [0.0] * self.config["arm_teleop"]["num_arm_joints"]
        return external_torque

    def update_communication(self, leader_arm_pos, leader_gripper_pos):
        if self.server is None:
            return
        grip_max = getattr(self, "gripper_limit_max", 0.8) or 0.8
        norm_gripper = float(np.clip(float(leader_gripper_pos) / grip_max, 0.0, 1.0))
        self.server.command_joint_state(
            np.concatenate([leader_arm_pos, np.atleast_1d(norm_gripper)])
        )

    def shut_down(self):
        super().shut_down()
        if hasattr(self, "server") and self.server is not None:
            if hasattr(self.server, "stop"):
                self.server.stop()
            elif hasattr(self.server, "close"):
                self.server.close()


def main(args=None):
    rclpy.init(args=args)
    factr_teleop_sim = None

    try:
        factr_teleop_sim = FACTRTeleopSim()
        rclpy.spin(factr_teleop_sim)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        if factr_teleop_sim is not None:
            factr_teleop_sim.get_logger().info("Keyboard interrupt received. Shutting down...")
    finally:
        if factr_teleop_sim is not None:
            factr_teleop_sim.shut_down()
            factr_teleop_sim.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

