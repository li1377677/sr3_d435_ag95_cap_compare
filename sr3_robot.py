# -*- coding: utf-8 -*-
"""珞石 SR3 的 xCoreSDK 适配层。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

import config
from geometry import base_pose_to_world_pose


def _load_sdk() -> Any:
    """加载 Windows SDK，并保持 DLL 搜索目录句柄存活。"""
    sdk_dir = Path(config.SDK_DIR)
    if not sdk_dir.is_dir():
        raise FileNotFoundError(f"找不到 xCoreSDK Windows 目录：{sdk_dir}")
    if hasattr(os, "add_dll_directory"):
        _load_sdk.dll_handle = os.add_dll_directory(str(sdk_dir))
    if str(sdk_dir) not in sys.path:
        sys.path.insert(0, str(sdk_dir))
    try:
        import xCoreSDK_python  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "无法加载 xCoreSDK_python；请在 VSCode 中选择项目 .venv 的 Python 3.12。"
        ) from exc
    if not hasattr(xCoreSDK_python, "xMateRobot"):
        raise RuntimeError("当前 SDK 没有 xMateRobot，SDK 与 Python 版本不匹配。")
    return xCoreSDK_python


_load_sdk.dll_handle = None


def _check(ec: dict[str, Any], operation: str) -> None:
    if ec.get("ec", 0) != 0:
        raise RuntimeError(
            f"{operation}失败：错误码={ec.get('ec')}，信息={ec.get('message', '')}"
        )


class SR3Robot:
    """只封装本项目需要的 SR3 连接、读位姿和 NRT 运动接口。"""

    # 基座标定缓存；放类属性上，测试里用 __new__ 造出来的实例也有默认值。
    _base_frame_cache: np.ndarray | None = None
    # 界面刷新限流（类属性同上，保证 __new__ 出来的实例也可用）。
    pump_interval_s: float = 0.08
    _last_pump_at: float = 0.0

    def __init__(self, ip: str = config.ROBOT_IP, local_ip: str = config.LOCAL_IP):
        self.sdk = _load_sdk()
        self.ip = ip
        self.local_ip = local_ip
        self.robot = None
        self.start_joints: list[float] | None = None
        self._last_motion_event: dict[str, Any] | None = None
        self._conf_opt_reported = False
        self._base_frame_cache: np.ndarray | None = None
        # 长等待期间用来刷新相机窗口的回调（由 vision_grasp 注入）。
        self.pump_callback: Any = None
        # High-priority motion monitor; called on every wait iteration, independently
        # from the throttled UI pump callback.
        self.motion_callback: Any = None
        self.pump_interval_s = 0.08
        self._last_pump_at = 0.0
        self.status_text = ""
        # 每段运动耗时，用来判断"调速度"到底有没有生效。
        self.motion_times: list[float] = []
        self.motion_labels: list[str] = []

    def pump(self) -> None:
        """在运动/夹爪的等待循环里刷新一次界面。

        抓取时主线程会卡在 wait_until_target 的轮询里十几秒，期间没有任何
        imshow/waitKey，Windows 会把窗口标成"未响应"。这里让等待循环顺手把
        画面刷一下。刷新失败（比如窗口被关掉）只停用回调，绝不影响运动。

        刷新本身要抓帧+画中文+imshow，约 30-40 ms；等待循环每轮都刷的话会
        明显拖慢动作完成判定，所以限流到约 12 Hz。
        """
        callback = self.pump_callback
        if callback is None:
            return
        now = time.monotonic()
        if now - self._last_pump_at < self.pump_interval_s:
            return
        self._last_pump_at = now
        try:
            callback()
        except Exception as exc:  # noqa: BLE001 - 界面问题不能影响运动
            self.pump_callback = None
            print(f"界面刷新已停用（不影响运动）：{exc}")

    def connect(self) -> None:
        self.robot = self.sdk.xMateRobot(self.ip, self.local_ip)
        self._base_frame_cache = None
        ec: dict[str, Any] = {}
        self.robot.connectToRobot(ec)
        _check(ec, "连接 SR3")
        self.disable_conf_constraint()

    def disable_conf_constraint(self) -> None:
        """关闭"按轴配置(confData)解逆解"。

        控制器解笛卡尔目标时默认会沿用当前轴配置；一旦目标需要换一条关节
        分支（肩/肘/腕翻转），就会直接报 -50021「指定conf参数下目标点无解，
        请检查数值或不设置confData」，或者 calcIk 报 -32。现场表现就是
        "稍微挪一点就说不可达、手动拖过去又能抓"。

        xCoreSDK 文档：setDefaultConfOpt(False) = 不使用 confData，
        逆解时选取机械臂当前轴角度的最近解。
        """
        robot = self._require_robot()
        if not hasattr(robot, "setDefaultConfOpt"):
            print("提示：当前 SDK 没有 setDefaultConfOpt，跳过轴配置约束设置。")
            return
        ec: dict[str, Any] = {}
        try:
            robot.setDefaultConfOpt(False, ec)
        except Exception as exc:
            print(f"关闭 SR3 轴配置约束失败（不影响后续流程）：{exc}")
            return
        if ec.get("ec", 0) != 0:
            print(
                "关闭 SR3 轴配置约束返回错误："
                f"错误码={ec.get('ec')}，信息={ec.get('message', '')}"
            )
            return
        if self._conf_opt_reported:
            return
        self._conf_opt_reported = True
        print("SR3 已关闭轴配置(confData)约束：逆解改用'离当前关节角最近'的解。")
        current = self.get_conf_data()
        if current:
            print(f"SR3 当前轴配置 confData={current}")

    def get_conf_data(self) -> list[int]:
        """读取当前法兰位姿的轴配置数据，仅用于日志。"""
        robot = self._require_robot()
        ec: dict[str, Any] = {}
        try:
            posture = robot.cartPosture(self.sdk.CoordinateType.flangeInBase, ec)
        except Exception:
            return []
        if ec.get("ec", 0) != 0 or posture is None:
            return []
        try:
            return [int(value) for value in list(posture.confData)]
        except Exception:
            return []

    def disconnect(self) -> None:
        if self.robot is not None:
            try:
                # 自动模式下用手推不动机械臂；退出时切回手动，方便之后拖动示教。
                try:
                    if str(config.OPERATE_MODE).strip().lower() == "automatic":
                        self.robot.setOperateMode(self.sdk.OperateMode.manual, {})
                        print("已把 SR3 切回手动模式（自动模式下拖不动机械臂）。")
                except Exception:
                    pass
                ec: dict[str, Any] = {}
                self.robot.setNoneEventWatcher(self.sdk.Event.moveExecution, ec)
                self.robot.disconnectFromRobot({})
            finally:
                self.robot = None

    def __enter__(self) -> "SR3Robot":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.disconnect()

    def _require_robot(self) -> Any:
        if self.robot is None:
            raise RuntimeError("SR3 尚未连接")
        return self.robot

    def get_pose_rpy(self) -> np.ndarray:
        """读取法兰相对基座的 [x,y,z,rx,ry,rz]，米和弧度。"""
        robot = self._require_robot()
        ec: dict[str, Any] = {}
        values = robot.posture(self.sdk.CoordinateType.flangeInBase, ec)
        _check(ec, "读取 SR3 法兰位姿")
        pose = np.asarray(list(values), dtype=float)
        if pose.shape != (6,) or not np.all(np.isfinite(pose)):
            raise RuntimeError(f"SR3 位姿格式异常：{pose!r}")
        return pose

    def get_pose_quaternion(self) -> np.ndarray:
        pose = self.get_pose_rpy()
        # xCoreSDK 的 posture() 字段顺序是 [rx, ry, rz]，直接交给 SciPy。
        quat = Rotation.from_euler("xyz", pose[3:]).as_quat()
        return np.concatenate([pose[:3], quat])

    def get_joints(self) -> list[float]:
        robot = self._require_robot()
        ec: dict[str, Any] = {}
        values = list(robot.jointPos(ec))
        _check(ec, "读取 SR3 关节角")
        if len(values) < 6:
            raise RuntimeError(f"SR3 关节角数量异常：{values!r}")
        return [float(value) for value in values[:6]]

    def base_pose_to_command_pose(self, pose_rpy: np.ndarray) -> np.ndarray:
        """把基坐标系下的法兰位姿转换成 SDK 运动接口使用的外部参考位姿。

        SR3 控制器允许单独标定基坐标系。当前现场基坐标的 B 角配置为 60 度，
        因此 posture(flangeInBase) 不能直接传给 model.calcIk/MoveJ/MoveL。
        """
        pose = np.asarray(pose_rpy, dtype=float).reshape(6)
        base_in_world = self.validate_base_frame()
        result = base_pose_to_world_pose(pose, base_in_world)
        if result.shape != (6,) or not np.all(np.isfinite(result)):
            raise RuntimeError(f"SR3 基坐标位姿转换结果异常：{result!r}")
        return result

    def get_base_frame_pose(self) -> np.ndarray:
        """读取基座相对 SDK 世界参考系的 [x,y,z,rx,ry,rz]。"""
        robot = self._require_robot()
        ec: dict[str, Any] = {}
        pose = np.asarray(robot.baseFrame(ec), dtype=float)
        _check(ec, "读取 SR3 基坐标系")
        if pose.shape != (6,) or not np.all(np.isfinite(pose)):
            raise RuntimeError(f"SR3 基座坐标系位姿格式异常：{pose!r}")
        return pose

    def validate_base_frame(self, *, refresh: bool = False) -> np.ndarray:
        """确保控制器中的基座姿态与项目坐标配置一致。

        基座标定运行中不会变，所以把结果缓存下来：一次抓取预检要对同一个目标
        做十几轮 IK/路径检查，每轮都去控制器读一遍 baseFrame，会让"按 G 之后
        干等十几秒才有动作"。真正运动前用 refresh=True 强制重读。
        """
        if self._base_frame_cache is not None and not refresh:
            return self._base_frame_cache.copy()
        base_pose = self.get_base_frame_pose()
        actual_angles_deg = np.degrees(base_pose[3:])
        expected_angles_deg = np.asarray(config.BASE_FRAME_RPY_DEG, dtype=float)
        error_deg = (actual_angles_deg - expected_angles_deg + 180.0) % 360.0 - 180.0
        if np.any(np.abs(error_deg) > config.BASE_FRAME_ANGLE_TOLERANCE_DEG):
            raise RuntimeError(
                "控制器 SR3 baseFrame 与项目配置不一致："
                f"实际 A/B/C={np.round(actual_angles_deg, 2).tolist()} 度，"
                f"期望 {list(config.BASE_FRAME_RPY_DEG)}±"
                f"{config.BASE_FRAME_ANGLE_TOLERANCE_DEG:.2f} 度。"
                "请先在 Robot Assist 核对基座标定；程序已拒绝运动。"
            )
        self._base_frame_cache = base_pose
        return base_pose.copy()

    def offset_pose_world_z(self, pose_rpy: np.ndarray, distance_m: float) -> np.ndarray:
        """在 SDK 世界坐标的竖直 Z 方向偏移一个基座坐标系位姿。"""
        pose = np.asarray(pose_rpy, dtype=float).reshape(6).copy()
        base_in_world = self.validate_base_frame()
        base_rotation_in_world = Rotation.from_euler("xyz", base_in_world[3:]).as_matrix()
        pose[:3] += base_rotation_in_world.T @ np.array([0.0, 0.0, float(distance_m)])
        return pose

    def resolve_operate_mode(self) -> Any:
        """把 config.OPERATE_MODE 解析成 SDK 的操作模式枚举。"""
        mode = str(config.OPERATE_MODE).strip().lower()
        if mode == "automatic":
            return self.sdk.OperateMode.automatic
        if mode == "manual":
            return self.sdk.OperateMode.manual
        raise ValueError(
            f"OPERATE_MODE 只能是 'automatic' 或 'manual'，当前为：{config.OPERATE_MODE!r}"
        )

    def configure_collision_detection(self) -> None:
        """Apply the explicitly configured controller collision-detection setting."""
        robot = self._require_robot()
        if config.DISABLE_CONTROLLER_COLLISION_DETECTION:
            disable_collision = getattr(robot, "disableCollisionDetection", None)
            if disable_collision is None:
                raise RuntimeError(
                    "当前 SR3 SDK 对象没有 disableCollisionDetection；"
                    "为避免程序与控制器设置不一致，已停止，未继续准备运动。"
                )
            collision_ec: dict[str, Any] = {}
            disable_collision(collision_ec)
            _check(collision_ec, "关闭 SR3 控制器碰撞检测")
            print("SR3 控制器碰撞检测已关闭（SDK 调用成功）。")

    def prepare_motion(self) -> None:
        """开启 SDK 非实时运动模式；该函数只在明确打开运动开关后调用。"""
        robot = self._require_robot()
        self.configure_collision_detection()
        # 真正要动之前强制重读一次基座标定（预检期间用的是缓存值）。
        self.validate_base_frame(refresh=True)
        # 每轮运动前再确认一次：控制器不允许被轴配置(confData)绑死，
        # 否则目标换关节分支时会被 -50021 直接拒绝。
        self.disable_conf_constraint()
        ec: dict[str, Any] = {}
        # 操作模式：珞石售后确认**手动模式有限速**，jointSpeed=1.0 也跑不满，
        # 程序化 NRT 运动要用自动模式（SDK 自带 move_command.py 示例同样如此）。
        mode = self.resolve_operate_mode()
        if str(config.OPERATE_MODE).strip().lower() == "automatic":
            try:
                robot.setOperateMode(mode, ec)
                _check(ec, "切换 SR3 自动模式")
            except Exception as exc:
                # 切不过去（例如控制器上有工程在跑）时退回手动，别把流程卡死。
                ec = {}
                robot.setOperateMode(self.sdk.OperateMode.manual, ec)
                try:
                    _check(ec, "切换 SR3 手动模式")
                except Exception as fallback_exc:
                    raise RuntimeError(
                        f"切换 SR3 自动模式失败：{exc}；回退手动模式也失败：{fallback_exc}。"
                        "请先在示教器恢复急停/控制器状态后重试。"
                    ) from exc
                print(
                    f"提示：切换到自动模式失败，已退回手动模式（手动模式有限速，会变慢）：{exc}"
                )
        else:
            robot.setOperateMode(mode, ec)
            _check(ec, "切换 SR3 手动模式")
        if not getattr(self, "_operate_mode_reported", False):
            self._operate_mode_reported = True
            if str(config.OPERATE_MODE).strip().lower() == "automatic":
                print("SR3 操作模式：自动（automatic）——手动模式有限速，自动模式才能跑满。")
            else:
                print("SR3 操作模式：手动（manual）——注意手动模式有限速，速度上不去。")
        # 顺序照 xCoreSDK 自带的 move_command.py：先定运动模式，再上电。
        self._apply_motion_control_mode()
        robot.setPowerState(True, ec)
        _check(ec, "SR3 上电")
        self._wait_power_on()
        # 清除控制器可能保留的在线速度倍率；1.0 表示按指令原速执行。
        robot.adjustSpeedOnline(1.0, ec)
        _check(ec, "设置 SR3 在线速度倍率")
        self._apply_acceleration()
        robot.setEventWatcher(self.sdk.Event.moveExecution, self._on_motion_event, ec)
        _check(ec, "设置 SR3 运动事件回调")

    def _apply_motion_control_mode(self) -> None:
        """设置 SDK 运动控制模式（nrt / rt）。

        我们的 moveAppend/moveStart 两种模式都能用：官方 move_example.py 用
        NrtCommandMode，官方 move_command.py 用 RtCommandMode + 网络延迟阈值。
        默认用现在能跑的 nrt；怀疑 NRT 模式对速度有上限时可以切 "rt" 做 A/B。
        """
        robot = self._require_robot()
        mode = str(config.MOTION_CONTROL_MODE).strip().lower()
        ec: dict[str, Any] = {}
        if mode == "nrt":
            robot.setMotionControlMode(self.sdk.MotionControlMode.NrtCommandMode, ec)
            _check(ec, "设置 SR3 非实时运动模式")
            return
        if mode == "rt":
            # 官方注释：控制器已经是实时模式时，要先切回非实时才能改网络延迟阈值。
            robot.setMotionControlMode(self.sdk.MotionControlMode.NrtCommandMode, ec)
            _check(ec, "先切回 SR3 非实时运动模式")
            ec = {}
            robot.setRtNetworkTolerance(20, ec)
            _check(ec, "设置 SR3 网络延迟阈值")
            ec = {}
            robot.setMotionControlMode(self.sdk.MotionControlMode.RtCommandMode, ec)
            _check(ec, "设置 SR3 实时运动模式")
            return
        raise ValueError(
            f"MOTION_CONTROL_MODE 只能是 'nrt' 或 'rt'，当前为：{config.MOTION_CONTROL_MODE!r}"
        )

    def _wait_power_on(self, timeout_s: float = 3.0) -> None:
        """确认真的上电成功。

        现场遇到过 setPowerState(True) 返回成功、但随后第一条运动报
        -17「该操作不允许在当前上下电状态下执行」的情况，所以这里读回状态确认。
        """
        robot = self._require_robot()
        deadline = time.monotonic() + timeout_s
        while True:
            ec: dict[str, Any] = {}
            try:
                state = robot.powerState(ec)
            except Exception:
                return
            if ec.get("ec", 0) != 0:
                return
            if state == self.sdk.PowerState.on:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"SR3 未能在 {timeout_s:.0f} 秒内上电（当前状态={state}）；"
                    "请检查急停/安全门/使能开关后再试。"
                )
            time.sleep(0.1)

    def _apply_acceleration(self) -> None:
        """读取并设置全局加减速度/加加速度（速度之外最容易被忽略的一环）。"""
        robot = self._require_robot()
        ec: dict[str, Any] = {}
        before = None
        try:
            acc_holder = self.sdk.PyTypeDouble()
            jerk_holder = self.sdk.PyTypeDouble()
            robot.getAcceleration(acc_holder, jerk_holder, ec)
            if ec.get("ec", 0) == 0:
                before = (float(acc_holder.content()), float(jerk_holder.content()))
        except Exception:
            before = None
        ec = {}
        robot.adjustAcceleration(
            float(config.MOTION_ACC_PERCENT), float(config.MOTION_JERK_PERCENT), ec
        )
        _check(ec, "设置 SR3 加减速度")
        after = self._read_acceleration()
        if not getattr(self, "_acceleration_reported", False):
            self._acceleration_reported = True
            print(
                "SR3 加减速度百分比："
                + (f"原值 {before[0]:.2f}/{before[1]:.2f} → " if before else "读取原值失败 → ")
                + f"现在 {after[0]:.2f}/{after[1]:.2f}（acc/jerk，1.00 = 系统预设）"
            )

    def _read_acceleration(self) -> tuple[float, float]:
        robot = self._require_robot()
        ec: dict[str, Any] = {}
        try:
            acc_holder = self.sdk.PyTypeDouble()
            jerk_holder = self.sdk.PyTypeDouble()
            robot.getAcceleration(acc_holder, jerk_holder, ec)
            if ec.get("ec", 0) == 0:
                return float(acc_holder.content()), float(jerk_holder.content())
        except Exception:
            pass
        return float(config.MOTION_ACC_PERCENT), float(config.MOTION_JERK_PERCENT)

    def _on_motion_event(self, info: dict[str, Any]) -> None:
        """只保存运动事件，回调线程内不执行耗时操作。"""
        self._last_motion_event = dict(info) if isinstance(info, dict) else None

    def _append_and_start(
        self,
        command: Any,
        *,
        target_pose: np.ndarray | None = None,
        target_joints: list[float] | None = None,
        joint_tolerance_rad: float | None = None,
        stop_condition: Any = None,
    ) -> None:
        commands = list(command) if isinstance(command, (list, tuple)) else [command]
        robot = self._require_robot()
        # 每次真正发运动前重读一次基座标定；预检期间走缓存，省掉成百次网络往返。
        self.validate_base_frame(refresh=True)
        self.pump()
        ec: dict[str, Any] = {}
        robot.moveReset(ec)
        _check(ec, "重置 SR3 运动队列")
        command_id = self.sdk.PyString()
        # 可以一次下发多条**同类型**指令（控制器会连续执行），这就是官方示例的写法，
        # 用来省掉每段之间的"等待完全停止 + 一次 moveReset/append/start 往返"。
        robot.moveAppend(commands, command_id, ec)
        _check(ec, "加入 SR3 运动指令")
        self._last_motion_event = None
        robot.moveStart(ec)
        _check(ec, "启动 SR3 运动")
        motion_started_at = time.monotonic()
        try:
            self.wait_until_target(
                command_id.content(), target_pose=target_pose, target_joints=target_joints,
                joint_tolerance_rad=joint_tolerance_rad,
                stop_condition=stop_condition,
            )
        finally:
            elapsed = time.monotonic() - motion_started_at
            label = self.status_text or "运动"
            self.motion_times.append(round(elapsed, 3))
            self.motion_labels.append(label)
            print(f"  · {label} 用时 {elapsed:.2f} s")

    def _motion_event_error(self, expected_command_id: str) -> str | None:
        """读取当前指令的控制器错误；事件未更新时交由实际位姿等待判断。"""
        robot = self._require_robot()
        ec: dict[str, Any] = {}
        try:
            info = robot.queryEventInfo(self.sdk.Event.moveExecution, ec)
        except Exception:
            return None
        if ec.get("ec", 0) != 0 or not isinstance(info, dict):
            return None
        if info.get("cmdID") != expected_command_id:
            return None
        error = info.get("error")
        if isinstance(error, dict) and error.get("ec", 0) != 0:
            return (
                f"错误码={error.get('ec')}，信息={error.get('message', '')}；"
                f"备注={info.get('remark', '')}"
            )
        return None

    def wait_until_target(
        self,
        expected_command_id: str,
        *,
        target_pose: np.ndarray | None = None,
        target_joints: list[float] | None = None,
        joint_tolerance_rad: float | None = None,
        stop_condition: Any = None,
        timeout_s: float = config.MOTION_TIMEOUT_S,
    ) -> None:
        """等待实测关节/法兰到达目标，并同时确认控制器回到空闲。"""
        robot = self._require_robot()
        deadline = time.monotonic() + timeout_s
        last_actual: list[float] | None = None
        started_at = time.monotonic()
        joint_tolerance = (
            config.JOINT_TOLERANCE_RAD
            if joint_tolerance_rad is None else float(joint_tolerance_rad)
        )
        if not np.isfinite(joint_tolerance) or joint_tolerance < 0:
            raise ValueError("关节到位容差必须是大于或等于 0 的有限弧度值")
        while time.monotonic() < deadline:
            if self.motion_callback is not None:
                self.motion_callback()
            self.pump()
            event = self._last_motion_event
            event_matches = event is not None and event.get("cmdID") == expected_command_id
            if event_matches:
                error = event.get("error")
                if isinstance(error, dict) and error.get("ec", 0) != 0:
                    raise RuntimeError(
                        "SR3 控制器拒绝运动："
                        f"错误码={error.get('ec')}，信息={error.get('message', '')}；"
                        f"备注={event.get('remark', '')}"
                    )
            else:
                # 事件回调还没送到，才去主动查一次；否则这又是一次无谓的网络往返，
                # 而每段运动都要轮询很多次，累计起来就是每段几百毫秒。
                event_error = self._motion_event_error(expected_command_id)
                if event_error:
                    raise RuntimeError(f"SR3 控制器拒绝运动：{event_error}")
            if target_joints is not None:
                last_actual = self.get_joints()
                reached = max(
                    abs(a - b) for a, b in zip(last_actual, target_joints)
                ) <= joint_tolerance
            elif target_pose is not None:
                actual_pose = self.get_pose_rpy()
                last_actual = actual_pose.tolist()
                position_error, rotation_error = self._pose_error(actual_pose, target_pose)
                reached = (
                    position_error <= config.POSE_POSITION_TOLERANCE_M
                    and rotation_error <= config.POSE_ROTATION_TOLERANCE_DEG
                )
            else:
                raise ValueError("等待运动必须提供目标法兰位姿或目标关节角")
            state_ec: dict[str, Any] = {}
            state = robot.operationState(state_ec)
            _check(state_ec, "读取 SR3 运动状态")
            if stop_condition is not None and stop_condition() and state == self.sdk.OperationState.idle:
                return
            if reached and state == self.sdk.OperationState.idle:
                return
            if (
                state == self.sdk.OperationState.idle
                and event_matches
                and time.monotonic() - started_at > 1.0
                and not bool(event.get("reachTarget", False))
            ):
                raise RuntimeError(
                    "SR3 运动事件结束但未到达目标："
                    f"备注={event.get('remark', '')}，当前值={last_actual}"
                )
            # 0.04 s：一次轮询本身还有 2~3 次 SDK 往返（约 60 ms），
            # 睡太久只会让"动作已完成"被更晚发现，白等。
            time.sleep(0.04)
        log_detail = self._latest_controller_errors()
        raise TimeoutError(
            f"SR3 未在 {timeout_s:.1f} 秒内到达目标；当前状态={state}，"
            f"当前值={last_actual}，控制器错误={log_detail}"
        )

    def _latest_controller_errors(self) -> str:
        robot = self._require_robot()
        ec: dict[str, Any] = {}
        try:
            logs = robot.queryControllerLog(5, {self.sdk.LogInfoLevel.error}, ec)
            if ec.get("ec", 0) != 0:
                return str(ec)
            return " | ".join(log.content for log in logs) or "无新错误日志"
        except Exception as exc:
            return f"读取失败：{exc}"

    @staticmethod
    def _pose_error(actual: np.ndarray, target: np.ndarray) -> tuple[float, float]:
        position_error = float(np.linalg.norm(actual[:3] - target[:3]))
        actual_rotation = Rotation.from_euler("xyz", actual[3:])
        target_rotation = Rotation.from_euler("xyz", target[3:])
        rotation_error = float(
            np.degrees((target_rotation.inv() * actual_rotation).magnitude())
        )
        return position_error, rotation_error

    def move_joints(
        self,
        joints: list[float],
        *,
        speed_percent: float | None = None,
        position_tolerance_rad: float | None = None,
        stop_condition: Any = None,
    ) -> None:
        current = self.get_joints()
        target = [float(value) for value in joints]
        tolerance = config.JOINT_TOLERANCE_RAD if position_tolerance_rad is None else float(position_tolerance_rad)
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("关节位置容差必须是大于或等于 0 的有限弧度值")
        if len(target) >= 6 and max(abs(a - b) for a, b in zip(current, target)) <= tolerance:
            print("SR3 已在目标关节容差内，跳过重复运动。")
            return
        # 默认让 speed 驱动关节轨迹，与自动倍率一致；jointSpeed 会覆盖 speed。
        command = self.sdk.MoveAbsJCommand(
            self.sdk.JointPosition(target), config.LINEAR_SPEED_MM_S, 0.0
        )
        joint_speed = config.JOINT_SPEED_PERCENT if speed_percent is None else float(speed_percent)
        if speed_percent is not None and not 0 < joint_speed <= 100:
            raise ValueError("关节速度百分比必须在 (0, 100] 内")
        if speed_percent is not None or config.MOVEJ_USE_JOINT_SPEED:
            command.jointSpeed = joint_speed / 100.0
        self._append_and_start(
            command,
            target_joints=target,
            joint_tolerance_rad=tolerance,
            stop_condition=stop_condition,
        )

    def move_cartesian_joints_batch(
        self,
        poses: list[np.ndarray],
        *,
        zone_mm: float | None = None,
    ) -> None:
        """把连续几个 MoveJ 合成一条批量指令下发（官方示例的写法）。

        作用：
        * 省掉每段之间的"等完全停止 + moveReset/append/start 往返 + 完成判定延迟"，
          软件侧每多合一段约省 0.3~0.5 s；
        * `zone_mm > 0` 时控制器会在中间点做圆滑过渡（不停顿），更快，但**会切角**
          ——所以默认 0：中间点仍然精确到位后停住，几何与逐段下发完全一致。

        注意 SDK 要求一次批次里必须是**同类型**指令，所以只能合并连续的 MoveJ。
        """
        if not poses:
            return
        zone = config.MOTION_BATCH_ZONE_MM if zone_mm is None else float(zone_mm)
        commands = []
        for pose_rpy in poses:
            pose = np.asarray(pose_rpy, dtype=float).reshape(6)
            self._advisory_check(
                "MoveJ 目标逆解", lambda: self.check_cartesian_ik(pose)
            )
            command = self.sdk.MoveJCommand(
                self.sdk.CartesianPosition(list(self.base_pose_to_command_pose(pose))),
                config.LINEAR_SPEED_MM_S,
                zone,
            )
            if config.MOVEJ_USE_JOINT_SPEED:
                command.jointSpeed = config.JOINT_SPEED_PERCENT / 100.0
            commands.append(command)
        self._append_and_start(commands, target_pose=np.asarray(poses[-1], dtype=float))

    def check_cartesian_ik(self, pose_rpy: np.ndarray) -> list[float]:
        """检查笛卡尔目标是否有逆解；不发送运动。"""
        robot = self._require_robot()
        pose = np.asarray(pose_rpy, dtype=float).reshape(6)
        command_pose = self.base_pose_to_command_pose(pose)
        ec: dict[str, Any] = {}
        joints = robot.model().calcIk(
            self.sdk.CartesianPosition(list(command_pose)), self.sdk.Toolset(), ec
        )
        _check(
            ec,
            f"检查 SR3 目标逆解（基坐标={pose.tolist()}，"
            f"SDK坐标={command_pose.tolist()}）",
        )
        return [float(value) for value in list(joints)[:6]]

    def check_linear_path(self, start_pose: np.ndarray, start_joints: list[float], target_pose: np.ndarray) -> None:
        """检查两点间直线轨迹是否可达；不发送运动。"""
        robot = self._require_robot()
        start_command_pose = self.base_pose_to_command_pose(start_pose)
        target_command_pose = self.base_pose_to_command_pose(target_pose)
        ec: dict[str, Any] = {}
        robot.checkPath(
            self.sdk.CartesianPosition(list(start_command_pose)),
            list(start_joints),
            self.sdk.CartesianPosition(list(target_command_pose)),
            ec,
        )
        _check(ec, "检查 SR3 直线轨迹")

    def _advisory_check(self, label: str, check: Any) -> None:
        """按配置处置预检结果：默认只告警，让控制器自己去拒绝不可达的点。"""
        try:
            check()
        except Exception as exc:
            if config.STRICT_IK_PREFLIGHT:
                raise
            print(f"预检告警（{label}，仍按指令发送运动，由控制器判断）：{exc}")

    def move_cartesian_joints(self, pose_rpy: np.ndarray) -> None:
        """使用 SDK 的 MoveJ 笛卡尔点位运动。

        calcIk 只用于可达性预检，不能直接把它的任意逆解分支当成
        MoveAbsJ 目标，否则可能从当前姿态跳到另一条关节分支。
        """
        pose = np.asarray(pose_rpy, dtype=float).reshape(6)
        self._advisory_check("MoveJ 目标逆解", lambda: self.check_cartesian_ik(pose))
        actual = self.get_pose_rpy()
        position_error, rotation_error = self._pose_error(actual, pose)
        if position_error <= 0.002 and rotation_error <= 0.5:
            print("SR3 已在笛卡尔目标附近，跳过重复运动。")
            return
        # 珞石售后明确要求：不设 jointSpeed，只给末端线速度。
        # 设了 jointSpeed（>=0 即生效）会覆盖"由 speed 折算出的关节速度"，
        # 而原来 speed 传 -1（默认低速档），于是 jointSpeed=1.0 实际跑得极慢。
        command = self.sdk.MoveJCommand(
            self.sdk.CartesianPosition(list(self.base_pose_to_command_pose(pose))),
            config.LINEAR_SPEED_MM_S,
            config.MOTION_ZONE_MM,
        )
        if config.MOVEJ_USE_JOINT_SPEED:
            command.jointSpeed = config.JOINT_SPEED_PERCENT / 100.0
        self._append_and_start(command, target_pose=pose)

    def move_linear(
        self,
        pose_rpy: np.ndarray,
        speed_mm_s: float | None = None,
        *,
        rotation_speed_deg_s: float | None = None,
        stop_condition: Any = None,
    ) -> None:
        """末端直线运动；可单独指定平移速度和姿态旋转速度。"""
        pose = np.asarray(pose_rpy, dtype=float).reshape(6)
        speed = float(
            config.LINEAR_SPEED_MM_S if speed_mm_s is None else speed_mm_s
        )
        self._advisory_check(
            "MoveL 直线轨迹",
            lambda: self.check_linear_path(self.get_pose_rpy(), self.get_joints(), pose),
        )
        command = self.sdk.MoveLCommand(
            self.sdk.CartesianPosition(list(self.base_pose_to_command_pose(pose))),
            speed,
            0.0,
        )
        rotation_speed = (
            config.LINEAR_ROT_SPEED_DEG_S
            if rotation_speed_deg_s is None
            else float(rotation_speed_deg_s)
        )
        command.rotSpeed = float(np.deg2rad(rotation_speed))
        self._append_and_start(command, target_pose=pose, stop_condition=stop_condition)
