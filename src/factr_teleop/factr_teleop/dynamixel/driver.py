# ---------------------------------------------------------------------------
# FACTR: Force-Attending Curriculum Training for Contact-Rich Policy Learning
# https://arxiv.org/abs/2502.17432
# Copyright (c) 2025 Jason Jingzhou Liu and Yulong Li

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ---------------------------------------------------------------------------
# Based on: 
# https://github.com/wuphilipp/gello_software/blob/main/gello/dynamixel/driver.py
# ---------------------------------------------------------------------------


from contextlib import nullcontext
from threading import Lock
from typing import Protocol, Sequence

import numpy as np
from dynamixel_sdk.group_sync_read import GroupSyncRead
from dynamixel_sdk.group_sync_write import GroupSyncWrite
from dynamixel_sdk.packet_handler import PacketHandler
from dynamixel_sdk.port_handler import PortHandler
from dynamixel_sdk.robotis_def import (
    COMM_SUCCESS,
    DXL_HIBYTE,
    DXL_HIWORD,
    DXL_LOBYTE,
    DXL_LOWORD,
)

ADDR_BAUD_RATE = 8
ADDR_RETURN_DELAY_TIME = 9
ADDR_OPERATING_MODE = 11
ADDR_PWM_LIMIT = 36
ADDR_TORQUE_ENABLE = 64
ADDR_GOAL_PWM = 100
LEN_GOAL_PWM = 2
ADDR_GOAL_CURRENT = 102
LEN_GOAL_CURRENT = 2
ADDR_PRESENT_POSITION = 132
LEN_PRESENT_POSITION = 4
ADDR_PRESENT_VELOCITY = 128
LEN_PRESENT_VELOCITY = 4
ADDR_GOAL_POSITION = 116
LEN_GOAL_POSITION = 4
TORQUE_ENABLE = 1
TORQUE_DISABLE = 0
CURRENT_CONTROL_MODE = 0
POSITION_CONTROL_MODE = 3
PWM_CONTROL_MODE = 16
PWM_LIMIT = 885

BAUD_RATE_TO_CODE = {
    9600: 0,
    57600: 1,
    115200: 2,
    1000000: 3,
    2000000: 4,
    3000000: 5,
    4000000: 6,
    4500000: 7,
}
CODE_TO_BAUD_RATE = {v: k for k, v in BAUD_RATE_TO_CODE.items()}

# Stall current/torque values at 12V in mA/Nm
TORQUE_TO_CURRENT_MAPPING = {
    "XC330_T288_T": 1000/1.150,
    "XM430_W210_T": 1000/1.304,
    "XM430_W350_T": 1000/1.783,
    "XL430_W250_T": 1000/1.077,
}

# Goal Current (Addr 102) LSB scale in mA per raw register unit (ROBOTIS e-Manual)
CURRENT_UNIT_MA = {
    "XC330_T288_T": 1.0,
    "XM430_W210_T": 2.69,
    "XM430_W350_T": 2.69,
}

# Servos without Goal Current control (mode 0) fall back to PWM control (mode 16)
PWM_ONLY_SERVOS = {"XL430_W250_T"}

# Stall PWM/torque values at 12V in PWM_units/Nm (885 max PWM / ~1.5 Nm stall torque)
TORQUE_TO_PWM_MAPPING = {
    "XL430_W250_T": PWM_LIMIT / 1.5,
}


def resolve_servo_control_modes(servo_types: Sequence[str]):
    """Resolve servo names (tolerating hyphens) to (operating_modes, torque_to_command_scalars)."""
    modes = []
    scalars = []
    for servo in servo_types:
        normalized = servo.replace("-", "_")
        if normalized in PWM_ONLY_SERVOS:
            modes.append(PWM_CONTROL_MODE)
            scalars.append(TORQUE_TO_PWM_MAPPING[normalized])
        elif normalized in TORQUE_TO_CURRENT_MAPPING:
            modes.append(CURRENT_CONTROL_MODE)
            unit_ma = CURRENT_UNIT_MA.get(normalized, 1.0)
            scalars.append(TORQUE_TO_CURRENT_MAPPING[normalized] / unit_ma)
        else:
            supported = sorted(set(TORQUE_TO_CURRENT_MAPPING) | set(TORQUE_TO_PWM_MAPPING))
            raise ValueError(f"Unsupported Dynamixel servo type '{servo}' (supported: {supported}).")
    return modes, np.array(scalars, dtype=float)


class DynamixelDriverProtocol(Protocol):
    def set_current(self, currents: Sequence[float]):
        """Set the current for the Dynamixel servos.

        Args:
            currents (Sequence[float]): A list of currents in mA.
        """
        ...

    def torque_enabled(self) -> bool:
        """Check if torque is enabled for the Dynamixel servos.

        Returns:
            bool: True if torque is enabled, False if it is disabled.
        """
        ...

    def set_torque_mode(self, enable: bool):
        """Set the torque mode for the Dynamixel servos.

        Args:
            enable (bool): True to enable torque, False to disable.
        """
        ...

    def get_positions(self) -> np.ndarray:
        """Get the current joint angles in radians.

        Returns:
            np.ndarray: An array of joint angles.
        """
        ...

    def close(self):
        """Close the driver."""


class DynamixelDriver(DynamixelDriverProtocol):
    def __init__(self, ids: Sequence[int], servo_types: Sequence[str], port: str = "/dev/ttyUSB0", baudrate: int = 4000000):
        self._ids = list(ids)
        if len(self._ids) != len(servo_types):
            raise ValueError("The length of ids must match servo_types")
        self._positions = None
        self._lock = Lock()

        self._servo_modes, self.torque_to_command_map = resolve_servo_control_modes(servo_types)
        self.torque_to_current_map = self.torque_to_command_map
        self._current_indices = [i for i, m in enumerate(self._servo_modes) if m == CURRENT_CONTROL_MODE]
        self._pwm_indices = [i for i, m in enumerate(self._servo_modes) if m == PWM_CONTROL_MODE]

        self._portHandler = PortHandler(port)
        self._packetHandler = PacketHandler(2.0)
        self._groupSyncRead = GroupSyncRead(
            self._portHandler, self._packetHandler, ADDR_PRESENT_VELOCITY, LEN_PRESENT_POSITION + LEN_PRESENT_VELOCITY,
        )
        self._groupSyncWrite = (
            GroupSyncWrite(self._portHandler, self._packetHandler, ADDR_GOAL_CURRENT, LEN_GOAL_CURRENT)
            if self._current_indices
            else None
        )
        self._groupSyncWritePwm = (
            GroupSyncWrite(self._portHandler, self._packetHandler, ADDR_GOAL_PWM, LEN_GOAL_PWM)
            if self._pwm_indices
            else None
        )
        if not self._portHandler.openPort():
            raise RuntimeError("Failed to open the port")
        if not self._portHandler.setBaudRate(baudrate):
            raise RuntimeError(f"Failed to change the baudrate, {baudrate}")

        for dxl_id in self._ids:
            if not self._groupSyncRead.addParam(dxl_id):
                raise RuntimeError(f"Failed to add parameter for Dynamixel with ID {dxl_id}")

        self._torque_enabled = False
        try:
            self.set_torque_mode(self._torque_enabled)
        except Exception as e:
            print(f"port: {port}, {e}")

    @property
    def torque_enabled(self) -> bool:
        return self._torque_enabled

    def set_torque_mode(self, enable: bool):
        torque_value = TORQUE_ENABLE if enable else TORQUE_DISABLE
        with getattr(self, "_lock", nullcontext()):
            for dxl_id in self._ids:
                dxl_comm_result, dxl_error = self._packetHandler.write1ByteTxRx(
                    self._portHandler, dxl_id, ADDR_TORQUE_ENABLE, torque_value
                )
                if dxl_comm_result != COMM_SUCCESS or dxl_error != 0:
                    raise RuntimeError(f"Failed to set torque mode for Dynamixel with ID {dxl_id}")
        self._torque_enabled = enable

    def close(self):
        self._portHandler.closePort()

    def _effective_mode(self, requested_mode: int, idx: int) -> int:
        if requested_mode == CURRENT_CONTROL_MODE and self._servo_modes[idx] == PWM_CONTROL_MODE:
            return PWM_CONTROL_MODE
        return requested_mode

    def set_operating_mode(self, mode: int):
        with getattr(self, "_lock", nullcontext()):
            for idx, dxl_id in enumerate(self._ids):
                target_mode = self._effective_mode(mode, idx)
                dxl_comm_result, dxl_error = self._packetHandler.write1ByteTxRx(
                    self._portHandler, dxl_id, ADDR_OPERATING_MODE, target_mode
                )
                if dxl_comm_result != COMM_SUCCESS or dxl_error != 0:
                    raise RuntimeError(f"Failed to set operating mode for Dynamixel with ID {dxl_id}")
    
    def verify_operating_mode(self, expected_mode: int):
        with getattr(self, "_lock", nullcontext()):
            for idx, dxl_id in enumerate(self._ids):
                target_mode = self._effective_mode(expected_mode, idx)
                mode, dxl_comm_result, dxl_error = self._packetHandler.read1ByteTxRx(
                    self._portHandler, dxl_id, ADDR_OPERATING_MODE
                )
                if dxl_comm_result != COMM_SUCCESS or dxl_error != 0 or mode != target_mode:
                    raise RuntimeError(f"Operating mode mismatch for Dynamixel ID {dxl_id}")

    def get_positions_and_velocities(self, tries=10):
        _positions = np.zeros(len(self._ids), dtype=int)
        _velocities = np.zeros(len(self._ids), dtype=int)

        with getattr(self, "_lock", nullcontext()):
            dxl_comm_result = None
            for _attempt in range(max(int(tries), 0) + 1):
                dxl_comm_result = self._groupSyncRead.txRxPacket()
                if dxl_comm_result == COMM_SUCCESS:
                    break
            if dxl_comm_result != COMM_SUCCESS:
                raise RuntimeError(f"Warning, communication failed: {dxl_comm_result}")

            for i, dxl_id in enumerate(self._ids):
                # read velocity data
                if self._groupSyncRead.isAvailable(dxl_id, ADDR_PRESENT_VELOCITY, LEN_PRESENT_VELOCITY):
                    velocity = self._groupSyncRead.getData(dxl_id, ADDR_PRESENT_VELOCITY, LEN_PRESENT_VELOCITY)
                    # apply sign correction
                    if velocity > 0x7FFFFFFF:
                        velocity -= 0x100000000
                    _velocities[i] = velocity
                else:
                    raise RuntimeError(f"Failed to get velocity for Dynamixel with ID {dxl_id}")

                # read position data
                if self._groupSyncRead.isAvailable(dxl_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION):
                    position = self._groupSyncRead.getData(dxl_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
                    # apply sign correction
                    if position > 0x7FFFFFFF:
                        position -= 0x100000000
                    _positions[i] = position
                else:
                    raise RuntimeError(f"Failed to get position for Dynamixel with ID {dxl_id}")
            
        self._positions = _positions
        self._velocities = _velocities
        
        # return positions and velocities in meaningful units
        positions_in_radians = _positions / 2048.0 * np.pi
        velocities_in_units = _velocities * 0.229 * 2 * np.pi / 60
        
        return positions_in_radians, velocities_in_units
    

    @staticmethod
    def _sync_write_int16(sync_write, id_value_pairs, label: str):
        if sync_write is None or not id_value_pairs:
            return
        sync_write.clearParam()
        try:
            for dxl_id, raw_val in id_value_pairs:
                val = int(raw_val)
                param_bytes = [DXL_LOBYTE(val), DXL_HIBYTE(val)]
                if not sync_write.addParam(dxl_id, param_bytes):
                    raise RuntimeError(f"Failed to set {label} for Dynamixel with ID {dxl_id}")
            dxl_comm_result = sync_write.txPacket()
            if dxl_comm_result != COMM_SUCCESS:
                raise RuntimeError(f"Failed to syncwrite {label}")
        finally:
            sync_write.clearParam()

    def set_current(self, currents: Sequence[float]):
        if len(currents) != len(self._ids):
            raise ValueError("The length of currents must match the number of servos")
        if not self._torque_enabled:
            raise RuntimeError("Torque must be enabled to set currents")

        clipped = np.clip(currents, -900, 900)
        pairs = [(self._ids[i], clipped[i]) for i in self._current_indices]
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                self._sync_write_int16(self._groupSyncWrite, pairs, "goal current")
        else:
            self._sync_write_int16(self._groupSyncWrite, pairs, "goal current")

    def set_pwm(self, pwms: Sequence[float]):
        if len(pwms) != len(self._ids):
            raise ValueError("The length of pwms must match the number of servos")
        if not self._torque_enabled:
            raise RuntimeError("Torque must be enabled to set PWM")

        clipped = np.clip(pwms, -PWM_LIMIT, PWM_LIMIT)
        pairs = [(self._ids[i], clipped[i]) for i in self._pwm_indices]
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                self._sync_write_int16(self._groupSyncWritePwm, pairs, "goal PWM")
        else:
            self._sync_write_int16(self._groupSyncWritePwm, pairs, "goal PWM")

    def set_torque(self, torques: Sequence[float]):
        if len(torques) != len(self._ids):
            raise ValueError("The length of torques must match the number of servos")
        if not self._torque_enabled:
            raise RuntimeError("Torque must be enabled to set torques")

        scaled = self.torque_to_command_map * np.asarray(torques, dtype=float)
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                self._write_scaled_torques(scaled)
        else:
            self._write_scaled_torques(scaled)

    def _write_scaled_torques(self, scaled: np.ndarray):
        if self._current_indices:
            current_vals = np.clip(scaled, -900, 900)
            self._sync_write_int16(
                self._groupSyncWrite,
                [(self._ids[i], current_vals[i]) for i in self._current_indices],
                "goal current",
            )
        if self._pwm_indices:
            pwm_vals = np.clip(scaled, -PWM_LIMIT, PWM_LIMIT)
            self._sync_write_int16(
                self._groupSyncWritePwm,
                [(self._ids[i], pwm_vals[i]) for i in self._pwm_indices],
                "goal PWM",
            )
     

def main():
    # script for testing purposes
    ids = [1, 2, 3, 4, 5, 6, 7]
    port = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT8ISV6J-if00-port0"

    try:
        driver = DynamixelDriver(ids, ["XM430_W210_T"] * len(ids), port=port, baudrate=4000000)
    except FileNotFoundError:
        print(f"Port {port} not found. Please check the connection.")
        return

    driver.set_operating_mode(0)
    driver.set_torque_mode(True)

    try:
        while True:
            positions, _ = driver.get_positions_and_velocities()
            print(f"Current joint positions for IDs {ids}: {positions}")

            current_values = [0, 0, 0, 0, 0, 0, 0.0]
            driver.set_current(current_values)
    except KeyboardInterrupt:
        driver.set_torque_mode(False)
        driver.close()

if __name__ == "__main__":
    main()
