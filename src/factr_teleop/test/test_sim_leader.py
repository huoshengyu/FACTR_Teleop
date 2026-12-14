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

from unittest.mock import MagicMock, patch
import math
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import WrenchStamped
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String

from factr_teleop.dynamixel.driver import (
    CURRENT_CONTROL_MODE,
    CURRENT_UNIT_MA,
    PWM_CONTROL_MODE,
    PWM_LIMIT,
    TORQUE_TO_CURRENT_MAPPING,
    DynamixelDriver,
    resolve_servo_control_modes,
)
from factr_teleop.factr_calibrate import compute_joint_offsets, infer_joint_sign
from factr_teleop.factr_sim_leader import FACTRSimLeader
from factr_teleop.factr_teleop_ur_ros import FACTRTeleopUR5eROS2


@pytest.fixture(scope='module', autouse=True)
def ros_context():
    rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


def _create_mock_factr(config_file: str, **extra_params):
    # Temporarily override Node.__init__ parameter_overrides via subclass wrapper
    orig_init = rclpy.node.Node.__init__

    def _to_param(k, v):
        if isinstance(v, bool):
            return Parameter(k, Parameter.Type.BOOL, v)
        if isinstance(v, int):
            return Parameter(k, Parameter.Type.INTEGER, v)
        if isinstance(v, float):
            return Parameter(k, Parameter.Type.DOUBLE, v)
        return Parameter(k, Parameter.Type.STRING, str(v))

    def wrapped_init(self_node, node_name, **kwargs):
        overrides = [
            Parameter('config_file', Parameter.Type.STRING, config_file),
            Parameter('use_mock_hardware', Parameter.Type.BOOL, True),
        ]
        for k, v in extra_params.items():
            overrides.append(_to_param(k, v))
        kwargs['parameter_overrides'] = overrides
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


def test_ur5e_config_limits_and_safety_defaults():
    node = _create_mock_factr('ur5e.yaml')
    try:
        assert np.all(node.arm_joint_limits_min <= -math.pi + 0.2)
        assert np.all(node.arm_joint_limits_max >= math.pi - 0.2)
        assert not node.enable_torque_feedback
        assert not node.enable_gripper_feedback
        assert node.null_space_kp == 0.0
        assert abs(node.follower_match_tolerance - math.pi / 6.0) < 1e-3
    finally:
        node.shut_down()
        node.destroy_node()


def test_ur5e_startup_follower_alignment_gate_and_ramp():
    node = _create_mock_factr(
        'ur5e.yaml',
        require_follower_match=True,
        follower_match_tolerance=math.pi / 6.0,
        startup_ramp_duration_s=0.15,
    )
    try:
        received_cmds = []
        sub_cmd = node.create_subscription(
            Float64MultiArray, 'forward_position_controller/commands', received_cmds.append, 10
        )

        # Leader parked at target while follower joint_states has not arrived yet
        leader_target = [0.4, -1.5, 0.2, -1.5, 0.0, 0.0]
        lmsg = JointState()
        lmsg.name = list(node.follower_joint_names)
        lmsg.position = list(leader_target)
        node._sim_leader_joint_state_callback(lmsg)
        node.control_loop_callback()
        rclpy.spin_once(node, timeout_sec=0.02)
        assert len(received_cmds) == 0

        # Follower joint_states arrives > pi/6 away -> still blocked
        far_js = JointState()
        far_js.name = list(node.follower_joint_names)
        far_js.position = [-1.0, -1.5, 0.2, -1.5, 0.0, 0.0]
        node._follower_joint_state_callback(far_js)
        node.control_loop_callback()
        rclpy.spin_once(node, timeout_sec=0.02)
        assert len(received_cmds) == 0

        # Follower joint_states arrives within pi/6 (diff = 0.2 rad) -> gate unlocks & ramps
        near_pos = [0.2, -1.5, 0.2, -1.5, 0.0, 0.0]
        near_js = JointState()
        near_js.name = list(node.follower_joint_names)
        near_js.position = list(near_pos)
        node._follower_joint_state_callback(near_js)
        node.control_loop_callback()
        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=0.01)
            if received_cmds:
                break
        assert len(received_cmds) >= 1
        # Initial ramped command must stay between follower pose and leader target (no step jump)
        assert near_pos[0] - 1e-6 <= received_cmds[0].data[0] < leader_target[0]

        # Wait past ramp duration and verify exact convergence to leader_target
        time.sleep(0.2)
        node.control_loop_callback()
        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=0.01)
        assert np.allclose(received_cmds[-1].data, leader_target, atol=1e-5)

        node.destroy_subscription(sub_cmd)
    finally:
        node.shut_down()
        node.destroy_node()


def test_ur5e_gripper_command_normalization_deadband_and_throttle():
    node = _create_mock_factr('ur5e.yaml')
    try:
        received_grip = []
        sub_grip = node.create_subscription(JointState, 'gripper_command', received_grip.append, 10)

        def send_grip(pos_rad: float):
            lmsg = JointState()
            lmsg.name = list(node.follower_joint_names) + ['gripper']
            lmsg.position = [0.0] * 6 + [pos_rad]
            node._sim_leader_joint_state_callback(lmsg)
            node.control_loop_callback()
            for _ in range(10):
                rclpy.spin_once(node, timeout_sec=0.005)

        # First publish (0.0 rad -> 0.0 normalized)
        send_grip(0.0)
        assert len(received_grip) == 1
        assert abs(received_grip[-1].position[0] - 0.0) < 1e-6

        # Below deadband (0.01 rad -> 0.0125 < 0.02) even after period -> suppressed
        time.sleep(0.06)
        send_grip(0.01)
        assert len(received_grip) == 1

        # Half trigger (0.4 rad -> 0.5 normalized) -> published
        send_grip(0.4)
        assert len(received_grip) == 2
        assert abs(received_grip[-1].position[0] - 0.5) < 1e-6

        # Immediate large change inside 20 Hz period -> throttled
        send_grip(0.8)
        assert len(received_grip) == 2

        # After 20 Hz period -> full closed (1.0 normalized) published
        time.sleep(0.06)
        send_grip(0.8)
        assert len(received_grip) == 3
        assert abs(received_grip[-1].position[0] - 1.0) < 1e-6

        node.destroy_subscription(sub_grip)
    finally:
        node.shut_down()
        node.destroy_node()


def test_ur5e_gripper_position_error_feedback_and_name_lookup():
    node = _create_mock_factr('ur5e.yaml')
    try:
        # Robotiq knuckle joint placed at index 0 (before arm joints) to test name lookup
        js = JointState()
        js.name = ['robotiq_85_left_knuckle_joint'] + list(node.follower_joint_names)
        js.position = [0.0] + [0.0] * 6  # Robotiq fully open (0.0 / 0.786)
        node._follower_joint_state_callback(js)

        fb = node.get_leader_gripper_feedback()
        assert fb is not None and fb['name'] == 'robotiq_85_left_knuckle_joint'

        # Leader squeezed closed (0.8 rad => 1.0) while follower is open (0.0) -> negative restoring torque
        tau_resist = node.gripper_feedback(0.8, 0.0, fb)
        assert tau_resist < -0.5

        # OnRobot finger_width (0.11 = open, 0.0 = closed) matches closed leader (0.8 => 1.0) when finger_width == 0.0
        js_onrobot = JointState()
        js_onrobot.name = list(node.follower_joint_names) + ['finger_width']
        js_onrobot.position = [0.0] * 6 + [0.0]
        node._follower_joint_state_callback(js_onrobot)
        fb_onrobot = node.get_leader_gripper_feedback()
        assert fb_onrobot is not None and fb_onrobot['name'] == 'finger_width'
        assert abs(node.gripper_feedback(0.8, 0.0, fb_onrobot)) < 1e-6
    finally:
        node.shut_down()
        node.destroy_node()


def test_dynamixel_servo_mapping_handles_mixed_pwm_and_current():
    servos = [
        'XL430_W250_T', 'XM430_W350_T', 'XL430-W250-T',
        'XC330_T288_T', 'XC330-T288-T', 'XC330_T288_T', 'XC330_T288_T',
    ]
    modes, scalars = resolve_servo_control_modes(servos)
    assert modes == [
        PWM_CONTROL_MODE, CURRENT_CONTROL_MODE, PWM_CONTROL_MODE,
        CURRENT_CONTROL_MODE, CURRENT_CONTROL_MODE, CURRENT_CONTROL_MODE, CURRENT_CONTROL_MODE,
    ]
    assert len(scalars) == 7 and np.all(scalars > 0.0)
    assert abs(scalars[0] - (PWM_LIMIT / 1.5)) < 1e-6
    assert abs(scalars[1] - (TORQUE_TO_CURRENT_MAPPING['XM430_W350_T'] / CURRENT_UNIT_MA['XM430_W350_T'])) < 1e-6
    assert abs(scalars[3] - TORQUE_TO_CURRENT_MAPPING['XC330_T288_T']) < 1e-6

    with pytest.raises(ValueError, match='Unsupported Dynamixel servo type'):
        resolve_servo_control_modes(['UNKNOWN_SERVO'])


def test_dynamixel_driver_mixed_mode_operating_mode_and_set_torque():
    class _StubPacketHandler:
        def __init__(self):
            self.writes = []

        def write1ByteTxRx(self, _port, dxl_id, addr, val):
            self.writes.append((dxl_id, addr, val))
            return 0, 0

    class _StubSyncWrite:
        def __init__(self):
            self.params = {}
            self.transmitted = []

        def addParam(self, dxl_id, data):
            self.params[dxl_id] = data
            return True

        def txPacket(self):
            self.transmitted.append(dict(self.params))
            return 0

        def clearParam(self):
            self.params.clear()

    servos = [
        'XL430_W250_T', 'XM430_W350_T', 'XL430_W250_T',
        'XC330_T288_T', 'XC330_T288_T', 'XC330_T288_T', 'XC330_T288_T',
    ]
    modes, scalars = resolve_servo_control_modes(servos)
    drv = DynamixelDriver.__new__(DynamixelDriver)
    drv._ids = [1, 2, 3, 4, 5, 6, 7]
    drv._servo_modes = modes
    drv.torque_to_command_map = scalars
    drv.torque_to_current_map = scalars
    drv._current_indices = [i for i, m in enumerate(modes) if m == CURRENT_CONTROL_MODE]
    drv._pwm_indices = [i for i, m in enumerate(modes) if m == PWM_CONTROL_MODE]
    drv._portHandler = None
    drv._packetHandler = _StubPacketHandler()
    drv._groupSyncWrite = _StubSyncWrite()
    drv._groupSyncWritePwm = _StubSyncWrite()
    drv._torque_enabled = True

    drv.set_operating_mode(CURRENT_CONTROL_MODE)
    written_modes = {dxl_id: val for dxl_id, _addr, val in drv._packetHandler.writes}
    assert written_modes == {1: PWM_CONTROL_MODE, 2: CURRENT_CONTROL_MODE, 3: PWM_CONTROL_MODE,
                             4: CURRENT_CONTROL_MODE, 5: CURRENT_CONTROL_MODE, 6: CURRENT_CONTROL_MODE, 7: CURRENT_CONTROL_MODE}

    drv.set_torque([0.2, -0.3, 0.1, 0.1, 0.0, 0.0, 0.0])
    assert len(drv._groupSyncWrite.transmitted) == 1
    assert sorted(drv._groupSyncWrite.transmitted[0].keys()) == [2, 4, 5, 6, 7]
    assert len(drv._groupSyncWritePwm.transmitted) == 1
    assert sorted(drv._groupSyncWritePwm.transmitted[0].keys()) == [1, 3]


def test_factr_calibrate_offset_and_sign_helpers():
    signs = [1, 1, 1, -1, 1, -1, 1]
    cal = [0.0, -1.5708, 0.0, -1.5708, 0.0, 0.0]
    true_offsets = [0.0, 2 * math.pi, -math.pi / 2, math.pi, 0.0, math.pi / 2, 0.35]
    raw = [
        (cal[i] / signs[i]) + true_offsets[i] + 0.02
        for i in range(6)
    ] + [0.35]

    offsets, aligned, errs = compute_joint_offsets(raw, cal, signs)
    assert np.allclose(offsets[:6], true_offsets[:6], atol=1e-6)
    assert abs(offsets[6] - 0.35) < 1e-6
    assert np.max(errs) < 0.05
    assert len(aligned) == 6
    assert infer_joint_sign(0.25) == 1
    assert infer_joint_sign(-0.25) == -1


def test_ur5e_ft_sensor_feedback_tare_and_jacobian():
    node = _create_mock_factr(
        'ur5e.yaml',
        torque_feedback_source='ft_sensor',
        torque_feedback_tare_samples=2,
    )
    try:
        # Before tare finishes -> returns zeros
        w1 = WrenchStamped()
        w1.wrench.force.z = 5.0
        node._ft_sensor_callback(w1)
        assert np.allclose(node.get_leader_arm_external_joint_torque(), 0.0)

        # Second tare sample establishes baseline (5.0 N) -> net 0 -> zero torque
        w2 = WrenchStamped()
        w2.wrench.force.z = 5.0
        node._ft_sensor_callback(w2)
        assert np.allclose(node.get_leader_arm_external_joint_torque(), 0.0)

        # Apply +10 N along tool X above baseline -> non-zero J^T * W torque
        w3 = WrenchStamped()
        w3.wrench.force.x = 10.0
        w3.wrench.force.z = 5.0
        node._ft_sensor_callback(w3)
        tau = node.get_leader_arm_external_joint_torque()
        assert tau.shape == (6,)
        assert np.linalg.norm(tau) > 1e-3
    finally:
        node.shut_down()
        node.destroy_node()


def test_ur5e_joint_states_effort_tare_subtraction():
    node = _create_mock_factr(
        'ur5e.yaml',
        torque_feedback_source='joint_states_tare',
        torque_feedback_tare_samples=2,
    )
    try:
        js = JointState()
        js.name = list(node.follower_joint_names)
        js.position = [0.0] * 6
        js.effort = [1.0, -4.0, 2.0, 0.5, -0.5, 0.1]

        node._follower_joint_state_callback(js)
        assert np.allclose(node.get_leader_arm_external_joint_torque(), 0.0)

        node._follower_joint_state_callback(js)
        assert np.allclose(node.get_leader_arm_external_joint_torque(), 0.0)

        js_loaded = JointState()
        js_loaded.name = list(node.follower_joint_names)
        js_loaded.position = [0.0] * 6
        js_loaded.effort = [1.5, -3.5, 2.0, 0.5, -0.5, 0.1]
        node._follower_joint_state_callback(js_loaded)
        tau = node.get_leader_arm_external_joint_torque()
        assert np.allclose(tau, [0.5, 0.5, 0.0, 0.0, 0.0, 0.0], atol=1e-6)
    finally:
        node.shut_down()
        node.destroy_node()


def test_ur5e_gripper_feedback_deadband():
    node = _create_mock_factr('ur5e.yaml')
    try:
        # Follower at 0.01 / 0.786 = 0.0127 normalized vs leader at 0.0 (error <= 0.02 deadband -> 0 torque)
        fb_small = {'name': 'robotiq_85_left_knuckle_joint', 'position': 0.01, 'effort': None}
        assert node.gripper_feedback(0.0, 0.0, fb_small) == 0.0

        # Error outside deadband -> non-zero feedback
        fb_open = {'name': 'robotiq_85_left_knuckle_joint', 'position': 0.0, 'effort': None}
        assert node.gripper_feedback(0.8, 0.0, fb_open) < -0.5
    finally:
        node.shut_down()
        node.destroy_node()


def test_vx300s_config_and_set_leader_joint_pos():
    node = _create_mock_factr('vx300s.yaml')
    try:
        assert len(node.null_space_joint_target) == node.num_arm_joints == 6
        assert node.enable_torque_feedback
        assert node.torque_feedback_source == 'joint_states'
        assert node.enable_gripper_feedback
        assert node.gripper_feedback_mode == 'position_error'
        assert 'left_finger' in node.follower_gripper_joint_names
        node.set_leader_joint_pos(np.zeros(node.num_arm_joints), 0.0)
    finally:
        node.shut_down()
        node.destroy_node()


def test_ur5e_ft_sensor_loads_follower_model_from_robot_description():
    node = _create_mock_factr(
        'ur5e.yaml',
        torque_feedback_source='ft_sensor',
        torque_feedback_tare_samples=1,
    )
    try:
        urdf_xml = """
        <robot name="test_follower_ur5e">
          <link name="base_link"/>
          <link name="l1"/><link name="l2"/><link name="l3"/>
          <link name="l4"/><link name="l5"/><link name="l6"/>
          <link name="tool0"/>
          <joint name="shoulder_pan_joint" type="revolute">
            <parent link="base_link"/><child link="l1"/>
            <origin xyz="0 0 0.2" rpy="0 0 0"/><axis xyz="0 0 1"/>
            <limit lower="-3.14" upper="3.14" effort="10" velocity="1"/>
          </joint>
          <joint name="shoulder_lift_joint" type="revolute">
            <parent link="l1"/><child link="l2"/>
            <origin xyz="0 0 0.2" rpy="0 0 0"/><axis xyz="0 1 0"/>
            <limit lower="-3.14" upper="3.14" effort="10" velocity="1"/>
          </joint>
          <joint name="elbow_joint" type="revolute">
            <parent link="l2"/><child link="l3"/>
            <origin xyz="0.5 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
            <limit lower="-3.14" upper="3.14" effort="10" velocity="1"/>
          </joint>
          <joint name="wrist_1_joint" type="revolute">
            <parent link="l3"/><child link="l4"/>
            <origin xyz="0.4 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
            <limit lower="-3.14" upper="3.14" effort="10" velocity="1"/>
          </joint>
          <joint name="wrist_2_joint" type="revolute">
            <parent link="l4"/><child link="l5"/>
            <origin xyz="0 0.1 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
            <limit lower="-3.14" upper="3.14" effort="10" velocity="1"/>
          </joint>
          <joint name="wrist_3_joint" type="revolute">
            <parent link="l5"/><child link="l6"/>
            <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 1 0"/>
            <limit lower="-3.14" upper="3.14" effort="10" velocity="1"/>
          </joint>
          <joint name="tool0_fixed" type="fixed">
            <parent link="l6"/><child link="tool0"/>
            <origin xyz="0 0 0.05" rpy="0 0 0"/>
          </joint>
        </robot>
        """
        node._robot_description_callback(String(data=urdf_xml))
        assert node.follower_pin_model is not None
        assert len(node.follower_pin_joint_pairs) == 6

        w_tare = WrenchStamped()
        node._ft_sensor_callback(w_tare)
        w_load = WrenchStamped()
        w_load.wrench.force.z = 10.0
        node._ft_sensor_callback(w_load)

        tau = node.get_leader_arm_external_joint_torque()
        assert tau.shape == (6,)
        assert np.linalg.norm(tau) > 0.1
    finally:
        node.shut_down()
        node.destroy_node()


def test_factr_teleop_sim_preserves_mujoco_server():
    from factr_teleop.factr_teleop_sim import FACTRTeleopSim

    orig_init = rclpy.node.Node.__init__

    def wrapped_init(self_node, node_name, **kwargs):
        kwargs['parameter_overrides'] = [
            Parameter('config_file', Parameter.Type.STRING, 'ur5e.yaml'),
            Parameter('use_mock_hardware', Parameter.Type.BOOL, True),
        ]
        return orig_init(self_node, node_name, **kwargs)

    fake_server = MagicMock()
    rclpy.node.Node.__init__ = wrapped_init
    try:
        with patch('factr_teleop.factr_teleop_sim.MujocoRobotServer', return_value=fake_server):
            node = FACTRTeleopSim()
        try:
            assert node.server is fake_server
            node.update_communication(np.zeros(6), 0.1)
            fake_server.command_joint_state.assert_called_once()
        finally:
            node.shut_down()
            node.destroy_node()
    finally:
        rclpy.node.Node.__init__ = orig_init
