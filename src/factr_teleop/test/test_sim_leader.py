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

import numpy as np
import pytest
import rclpy
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from factr_teleop.factr_sim_leader import FACTRSimLeader
from factr_teleop.factr_teleop_ur_ros import FACTRTeleopUR5eROS2


@pytest.fixture(scope='module', autouse=True)
def ros_context():
    rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


def _create_mock_factr(config_file: str):
    # Temporarily override Node.__init__ parameter_overrides via subclass wrapper
    orig_init = rclpy.node.Node.__init__

    def wrapped_init(self_node, node_name, **kwargs):
        kwargs['parameter_overrides'] = [
            Parameter('config_file', Parameter.Type.STRING, config_file),
            Parameter('use_mock_hardware', Parameter.Type.BOOL, True),
        ]
        return orig_init(self_node, node_name, **kwargs)

    rclpy.node.Node.__init__ = wrapped_init
    try:
        node = FACTRTeleopUR5eROS2()
    finally:
        rclpy.node.Node.__init__ = orig_init
    return node


@pytest.mark.parametrize('config_file', ['vx300s.yaml', 'ur5e.yaml'])
def test_sim_leader_joint_state_preserves_signs_and_forwards_commands(config_file):
    node = _create_mock_factr(config_file)
    try:
        received_cmds = []
        received_torques = []
        sub_cmd = node.create_subscription(
            Float64MultiArray, 'forward_position_controller/commands', received_cmds.append, 10
        )
        sub_tq = node.create_subscription(
            JointState, 'leader/feedback_torques', received_torques.append, 10
        )

        # Send unordered JointState with negative-sign joints 3 & 5 non-zero
        desired = [0.25, -0.40, 0.30, 0.55, -0.20, -0.45]
        msg = JointState()
        # Reverse order to verify name-based mapping
        msg.name = list(reversed(node.follower_joint_names)) + ['gripper']
        msg.position = list(reversed(desired)) + [0.35]
        msg.velocity = [0.0] * 7

        node._sim_leader_joint_state_callback(msg)
        arm_pos, _, grip_pos, _ = node.get_leader_joint_states()

        assert np.allclose(arm_pos, desired, atol=1e-6)
        assert abs(grip_pos - 0.35) < 1e-6

        node.control_loop_callback()
        for _ in range(50):
            rclpy.spin_once(node, timeout_sec=0.02)
            if received_cmds and received_torques:
                break

        assert len(received_cmds) >= 1
        assert np.allclose(received_cmds[-1].data, desired, atol=1e-6)
        assert len(received_torques) >= 1
        assert len(received_torques[-1].effort) == 7
        assert all(np.isfinite(v) for v in received_torques[-1].effort)

        # Verify NaN efforts from mock_components JointState do not poison feedback torques
        nan_js = JointState()
        nan_js.name = list(node.follower_joint_names)
        nan_js.effort = [float('nan')] * 6
        node._follower_joint_state_callback(nan_js)
        assert np.allclose(node.get_leader_arm_external_joint_torque(), 0.0)

        node.destroy_subscription(sub_cmd)
        node.destroy_subscription(sub_tq)
    finally:
        node.shut_down()
        node.destroy_node()


def test_sim_leader_collision_resistance_scales_with_velocity():
    node = _create_mock_factr('vx300s.yaml')
    try:
        coll_msg = JointState()
        coll_msg.name = list(node.follower_joint_names)
        # Repulsive torque on waist (+2.0 Nm) -> moving waist negative (-vel) opposes it
        coll_msg.effort = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        node._collision_info_callback(coll_msg)
        coll_info = node.get_collision_info()

        tau_rest = node.collision_avoidance(np.zeros(6), np.zeros(6), coll_info)
        assert np.allclose(tau_rest, 0.0)

        tau_toward = node.collision_avoidance(np.zeros(6), np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), coll_info)
        assert tau_toward[0] > 0.0

        tau_away = node.collision_avoidance(np.zeros(6), np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), coll_info)
        assert abs(tau_away[0]) < 1e-9
    finally:
        node.shut_down()
        node.destroy_node()


def test_factr_sim_leader_cli_node_jogs_and_clamps():
    sim_node = FACTRSimLeader(config_file='vx300s.yaml', interactive=False)
    try:
        sim_node.jog_joint(0, 0.5)
        assert abs(sim_node.arm_pos[0] - 0.5) < 1e-6

        # Exceeding joint limit should clamp safely
        sim_node.jog_joint(0, 100.0)
        assert sim_node.arm_pos[0] <= sim_node.limits_max[0] + 1e-9

        sim_node.reset_home()
        assert np.allclose(sim_node.arm_pos, 0.0)
    finally:
        sim_node.destroy_node()
