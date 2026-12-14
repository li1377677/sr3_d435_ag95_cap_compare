# -*- coding: utf-8 -*-
"""大寰 AG95 的 xPanel RS-485 Modbus-RTU 控制。"""

from __future__ import annotations

import time
from typing import Any

import config


REG_INIT_COMMAND = 0x0100
REG_FORCE = 0x0101
REG_POSITION_COMMAND = 0x0103
REG_INIT_STATE = 0x0200
REG_GRIP_STATE = 0x0201
REG_POSITION_FEEDBACK = 0x0202
REG_SAVE = 0x0300
REG_DEVICE_ID = 0x0302

INIT_STATE_NAMES = {0: "未初始化", 1: "初始化成功", 2: "初始化中"}
GRIP_STATE_NAMES = {0: "运动中", 1: "到达位置", 2: "夹住物体", 3: "物体掉落"}


class AG95Gripper:
    """通过 SR3 xPanel 直接读写 AG95 的标准 Modbus 寄存器。"""

    def __init__(self, sr3_robot: Any):
        self.sr3 = sr3_robot
        self.sdk = sr3_robot.sdk
        self._enabled = False
        self._device_id: int | None = None
        # 长等待期间刷新相机窗口，避免抓取时窗口"未响应"。
        self.pump_callback: Any = None

    def _pump(self) -> None:
        callback = self.pump_callback
        if callback is None:
            return
        try:
            callback()
        except Exception as exc:  # noqa: BLE001 - 界面问题不能影响夹爪动作
            self.pump_callback = None
            print(f"界面刷新已停用（不影响夹爪）：{exc}")

    def enable(self) -> None:
        if self._enabled:
            return
        ec: dict[str, Any] = {}
        self.sr3.robot.setxPanelRS485(self.sdk.xPanelOptVout.supply24v, True, ec)
        self._require_ok(ec, "开启 xPanel 24V 和 RS-485")
        time.sleep(1.5)
        self._enabled = True

    @staticmethod
    def _require_ok(ec: dict[str, Any], operation: str) -> None:
        if ec.get("ec", 0) != 0:
            raise RuntimeError(
                f"{operation}失败：错误码={ec.get('ec')}，信息={ec.get('message', '')}"
            )

    def read_registers(self, address: int, count: int) -> list[int]:
        """一次 Modbus 事务读连续多个寄存器。

        0x0200/0x0201/0x0202（初始化状态/夹持状态/位置）是连续的，原本分 3 次
        读要 3 个来回；合成一次以后轮询快很多，夹爪的"闭合等待"明显变短。
        """
        self.enable()
        count = int(count)
        last_error: dict[str, Any] = {}
        retries = max(1, int(config.GRIPPER_READ_RETRIES))
        for attempt in range(1, retries + 1):
            values = self.sdk.PyTypeVectorInt([0] * count)
            ec: dict[str, Any] = {}
            self.sr3.robot.XPRWModbusRTUReg(
                config.GRIPPER_SLAVE_ID,
                0x03,
                address,
                "uint16",
                count,
                values,
                False,
                ec,
            )
            if ec.get("ec", 0) == 0:
                result = [int(value) for value in values.content()]
                if len(result) != count:
                    raise RuntimeError(
                        f"AG95 寄存器 0x{address:04X} 返回 {len(result)} 个值，期望 {count}"
                    )
                return result
            last_error = ec
            if attempt < retries:
                print(
                    f"AG95 读取寄存器 0x{address:04X} 第 {attempt}/{retries} 次失败，"
                    f"错误码={ec.get('ec')}，信息={ec.get('message', '')}；稍后重试。"
                )
                time.sleep(max(0.0, float(config.GRIPPER_READ_RETRY_DELAY_S)))
        raise RuntimeError(
            f"读取 AG95 寄存器 0x{address:04X} 失败："
            f"错误码={last_error.get('ec')}，信息={last_error.get('message', '')}"
        )

    def read_register(self, address: int) -> int:
        return self.read_registers(address, 1)[0]

    def write_register(self, address: int, value: int) -> None:
        self.enable()
        values = self.sdk.PyTypeVectorInt([int(value)])
        ec: dict[str, Any] = {}
        self.sr3.robot.XPRWModbusRTUReg(
            config.GRIPPER_SLAVE_ID,
            0x06,
            address,
            "uint16",
            1,
            values,
            False,
            ec,
        )
        self._require_ok(ec, f"写入 AG95 寄存器 0x{address:04X}")

    def read_state(self) -> dict[str, Any]:
        # 0x0200/0x0201/0x0202 连续，一次事务读完；设备 ID 不会变，读一次就缓存。
        values = None
        attempts = max(1, int(config.GRIPPER_STATE_VALIDATION_RETRIES))
        for attempt in range(attempts):
            init_state, grip_state, position = self.read_registers(REG_INIT_STATE, 3)
            values = (init_state, grip_state, position)
            if init_state in INIT_STATE_NAMES and grip_state in GRIP_STATE_NAMES and 0 <= position <= 1000:
                break
            if attempt + 1 < attempts:
                print(
                    f"AG95 状态寄存器值异常 {values}（期望初始化 0-2、夹持 0-3、位置 0-1000）；"
                    "重新读取。"
                )
                time.sleep(max(0.0, float(config.GRIPPER_STATE_VALIDATION_DELAY_S)))
        else:
            raise RuntimeError(
                f"AG95 状态寄存器持续返回越界值 {values}；停止动作，请检查 xPanel/RS-485 通讯。"
            )
        if self._device_id is None:
            self._device_id = self.read_register(REG_DEVICE_ID)
        return {
            "device_id": self._device_id,
            "init_state": init_state,
            "init_state_name": INIT_STATE_NAMES.get(init_state, "未知"),
            "grip_state": grip_state,
            "grip_state_name": GRIP_STATE_NAMES.get(grip_state, "未知"),
            "position_per_mille": position,
        }

    def initialize(self, full_calibration: bool = False) -> dict[str, Any]:
        """初始化夹爪；A5 会完整寻找闭合和张开极限，动作范围更大。

        手册警告：0xA5 标定过程中会寻找最大/最小位置，**如果这两个位置被
        挡住，行程就会被记错**（例如把被夹物体的宽度当成 0 位置），之后
        位置反馈和"是否夹住"全都会失真。所以标定时两指之间必须是空的。
        """
        command = 0xA5 if full_calibration else 0x01
        self.write_register(REG_INIT_COMMAND, command)
        deadline = time.monotonic() + 12.0
        state = None
        while time.monotonic() < deadline:
            self._pump()
            state = self.read_register(REG_INIT_STATE)
            if state == 1:
                return {"command": f"0x{command:02X}", "state": state}
            time.sleep(0.25)
        raise TimeoutError(f"AG95 初始化超时，最后状态={state}")

    def save_config(self) -> None:
        """把当前参数（含标定行程）写入 flash，掉电保留。"""
        self.write_register(REG_SAVE, 1)

    def set_force(self, force_percent: int = config.GRIPPER_FORCE_PERCENT) -> None:
        force = max(20, min(100, int(force_percent)))
        self.write_register(REG_FORCE, force)

    def move(self, position_per_mille: int) -> dict[str, Any]:
        """写入位置指令并等待到达。

        必须区分"这条指令到达了"和"读到的还是上一条指令残留的到达状态"：
        写完寄存器立刻轮询，很容易在夹爪还没起动时就读到上一次的
        ``grip_state=1``，被误判成"闭合失败"，主循环就会又把夹爪张开。
        因此先记录指令前的位置反馈，等确认这条指令真的起动（状态变运动中，
        或位置反馈发生变化）之后，才接受终止状态。
        """
        position = max(0, min(1000, int(position_per_mille)))
        before = self.read_state()
        self.write_register(REG_POSITION_COMMAND, position)
        deadline = time.monotonic() + 8.0
        state: dict[str, Any] = before
        started = False
        while time.monotonic() < deadline:
            self._pump()
            state = self.read_state()
            if not started:
                if state["grip_state"] == 1 and abs(
                    state["position_per_mille"] - position
                ) <= 5:
                    # 已经在目标位置，无需运动。
                    return state
                if state["grip_state"] == 0 or abs(
                    state["position_per_mille"] - before["position_per_mille"]
                ) >= 5:
                    started = True
                else:
                    time.sleep(0.05)
                    continue
            if state["grip_state"] in (1, 2, 3):
                return state
            time.sleep(0.08)
        raise TimeoutError(f"AG95 运动超时，最后状态={state}")

    def open(self) -> dict[str, Any]:
        return self.move(config.GRIPPER_OPEN_POSITION)

    def close(self) -> dict[str, Any]:
        self.set_force()
        return self.move(config.GRIPPER_CLOSED_POSITION)

