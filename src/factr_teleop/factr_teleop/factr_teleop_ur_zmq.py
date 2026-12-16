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


import time
import numpy as np

import rclpy
from sensor_msgs.msg import JointState

from factr_teleop.factr_teleop import FACTRTeleop
from python_utils.zmq_messenger import ZMQPublisher, ZMQSubscriber
from python_utils.global_configs import ur_left_real_zmq_addresses, ur_right_real_zmq_addresses


def create_array_msg(data):
    msg = JointState()
    msg.position = list(map(float, data))
    return msg


class FACTRTeleopURZMQ(FACTRTeleop):
    """
    This class implements the required communication methods required by FACTRTeleopUR using
    ZMQ. Communication between the leader teleop arm and the follower UR arm is established
    using ZMQ subscribers and publishers. In addition, this class re-publishes all ZMQ communication
    to ROS via ROS publishers, such as the current UR joint states, the current UR joint
    position target commands, etc. 

    This class also demonstrates an example implementation of force-feedback for the leader gripper.
    The follower gripper publishes its torque information via ROS publisher. This class subscribes
    to the torque and computes joint torque for the leader gripper to achieve force-feedback.
    """

    def __init__(self):
        super().__init__()
        self.gripper_feedback_gain = self.config["controller"]["gripper_feedback"]["gain"]
        self.gripper_torque_ema_beta = self.config["controller"]["gripper_feedback"]["ema_beta"]
        self.gripper_external_torque = 0.0

    def set_up_communication(self):
        if self.name == "left":
            zmq_addresses = ur_left_real_zmq_addresses
        elif self.name == "right":
            zmq_addresses = ur_right_real_zmq_addresses
        else:
            raise ValueError(f"Invalid robot name '{self.name}'. Expected 'left' or 'right'.")

        # ZMQ publisher used to send joint position commands to the UR follower arm
        self.ur_cmd_pub = ZMQPublisher(zmq_addresses["joint_pos_cmd_pub"])
        # ZMQ subscriber used to get the current joint position and velocity of the UR follower arm
        self.ur_joint_state_sub = ZMQSubscriber(zmq_addresses["joint_state_sub"])
        # ROS publisher for re-publishing the current joint states of the UR follower arm
        self.obs_ur_state_pub = self.create_publisher(JointState, f'/ur/{self.name}/obs_ur_state', 10)
        # ROS publisher for re-publishing UR and gripper commands
        self.cmd_ur_pos_pub = self.create_publisher(JointState, f'/factr_teleop/{self.name}/cmd_ur_pos', 10)
        self.cmd_gripper_pos_pub = self.create_publisher(JointState, f'/factr_teleop/{self.name}/cmd_gripper_pos', 10)

        if self.enable_torque_feedback:
            # ZMQ subscriber used to get the extenral joint torque from the UR follower arm
            self.ur_torque_sub = ZMQSubscriber(zmq_addresses["joint_torque_sub"])
            while rclpy.ok() and self.ur_torque_sub.message is None:
                self.get_logger().info(
                    f"Has not received UR {self.name}'s external joint torques",
                    throttle_duration_sec=2.0,
                )
                time.sleep(0.1)
            # ROS publisher for re-publishing UR's external joint torque
            self.obs_ur_torque_pub = self.create_publisher(JointState, f'/ur/{self.name}/obs_ur_torque', 10)
        
        if self.enable_gripper_feedback:
            # ROS subscriber for getting the gripper's torque information
            self.obs_gripper_torque_pub = self.create_subscription(
                JointState, f'/gripper/{self.name}/obs_gripper_torque', 
                self._gripper_external_torque_callback, 
                1,
            )

    def _gripper_external_torque_callback(self, data):
        gripper_external_torque = data.position[0]
        self.gripper_external_torque = self.gripper_torque_ema_beta * self.gripper_external_torque + \
            (1-self.gripper_torque_ema_beta) * gripper_external_torque
        
    def get_leader_gripper_feedback(self):
        return self.gripper_external_torque
    
    def gripper_feedback(self, leader_gripper_pos, leader_gripper_vel, gripper_feedback):
        torque_gripper = -1.0*gripper_feedback / self.gripper_feedback_gain
        return torque_gripper
    
    def get_leader_arm_external_joint_torque(self):
        external_torque = self.ur_torque_sub.message
        if external_torque is None:
            return np.zeros(self.num_arm_joints)
        # re-publish UR external joint torque to ROS
        self.obs_ur_torque_pub.publish(create_array_msg(external_torque))
        return external_torque

    def update_communication(self, leader_arm_pos, leader_gripper_pos):
        # send leader arm position as joint position target to the follower UR arm
        self.ur_cmd_pub.send_message(leader_arm_pos)
        # re-publish joint position target command to ROS via ROS publisher
        self.cmd_ur_pos_pub.publish(create_array_msg(leader_arm_pos))

        # send gripper command to follower gripper
        self.cmd_gripper_pos_pub.publish(create_array_msg([leader_gripper_pos]))

        # publish the current UR follower arm joint state to ROS for behavior cloning
        # data collection purposes.
        ur_state = self.ur_joint_state_sub.message
        if ur_state is not None:
            self.obs_ur_state_pub.publish(create_array_msg(ur_state))
        

def main(args=None):
    rclpy.init(args=args)
    factr_teleop_ur_zmq = FACTRTeleopURZMQ()

    try:
        rclpy.spin(factr_teleop_ur_zmq)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        factr_teleop_ur_zmq.get_logger().info("Shutdown signal received. Shutting down...")
    finally:
        factr_teleop_ur_zmq.shut_down()
        factr_teleop_ur_zmq.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

