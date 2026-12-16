# -*- coding: utf-8 -*-
"""SR3 实时笛卡尔阻抗模式小幅位移检查。

本文件独立于 assembly.py。验证 SR3/Python 实时笛卡尔阻抗会话，
先保持起始 TCP 位姿，再沿基座 X 方向小幅移动并返回；不执行视觉、抓取、插入、J6 搜索或松爪。
"""
from __future__ import annotations

import argparse
import time
import threading
from types import SimpleNamespace
from datetime import timedelta
import numpy as np

import config
from force_io import read_cartesian_wrench
from sr3_robot import _load_sdk


# 小幅往返验证参数：先保持，再平滑移出、停留、返回，最后保持。
RT_INITIAL_HOLD_S = 1.0
RT_MOVE_SEGMENT_S = 1.5
RT_OFFSET_HOLD_S = 0.5
RT_FINAL_HOLD_S = 1.0
RT_TEST_DURATION_S = RT_INITIAL_HOLD_S + 2 * RT_MOVE_SEGMENT_S + RT_OFFSET_HOLD_S + RT_FINAL_HOLD_S
RT_MOVE_OFFSET_MM = 2.0
RT_MOVE_AXIS = "x"  # 实验用：目标偏移/验收方向，基座 x/y/z 之一
RT_AXIS_FLAT_INDEX = {"x": 3, "y": 7, "z": 11}  # 行优先 4x4 平移分量在 16 元素中的下标
RT_AXIS_XYZ_INDEX = {"x": 0, "y": 1, "z": 2}
RT_MOVE_POSITION_TOLERANCE_MM = 0.5
RT_MAX_ACTUAL_DISPLACEMENT_MM = 5.0
RT_TEST_LOG_INTERVAL_S = 0.25
# 3000 N/m × 2 mm 目标偏移 = 6 N 弹簧驱动力；500 N/m 时只有 1 N，实测位移 0.002 mm 未动。
RT_CARTESIAN_STIFFNESS = (3000.0, 3000.0, 3000.0, 100.0, 100.0, 100.0)
RT_DESIRED_WRENCH = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
RT_FILTER_HZ = 20.0
# SDK 实时控制说明建议用 1 ms 接收状态，避免实时异常状态被后续帧覆盖。
RT_STATE_PERIOD_MS = 1
RT_NETWORK_TOLERANCE_PERCENT = 60  # 珞石 SDK 文档建议 Windows 使用 60% 以上。
RT_STATE_STALE_TIMEOUT_S = 0.25
RT_STATE_MAX_DRAIN_PER_POLL = 200
RT_FINISH_TIMEOUT_S = 2.0
RT_MATRIX_ROW_TOLERANCE = 1e-8
RT_MATRIX_ROTATION_TOLERANCE = 1e-6
def _check(ec: dict, operation: str) -> None:
    """统一检查 SDK 通过 ec 返回的错误。"""
    if ec.get("ec", 0) != 0:
        raise RuntimeError(f"{operation}失败：错误码={ec.get('ec')}，信息={ec.get('message', '')}")


def validate_transform_matrix(value, label: str = "变换矩阵") -> np.ndarray:
    """验证 SDK 行优先 4×4 齐次变换，不修复、不归一化输入。"""
    try:
        values = np.asarray(value, dtype=float).reshape(-1)
    except Exception as exc:
        raise ValueError(f"{label}无法转换为数值矩阵：{exc}") from exc
    if values.size != 16:
        raise ValueError(f"{label}必须恰有16个元素，实际={values.size}")
    if not np.isfinite(values).all():
        raise ValueError(f"{label}包含 NaN 或 Inf")
    matrix = values.reshape(4, 4)
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=RT_MATRIX_ROW_TOLERANCE, rtol=0.0):
        raise ValueError(f"{label}最后一行非法：{matrix[3].tolist()}，期望 [0,0,0,1]")
    rotation = matrix[:3, :3]
    orthogonality_error = float(np.linalg.norm(rotation.T @ rotation - np.eye(3), ord="fro"))
    determinant = float(np.linalg.det(rotation))
    if orthogonality_error > RT_MATRIX_ROTATION_TOLERANCE:
        raise ValueError(f"{label}旋转矩阵不正交：Frobenius误差={orthogonality_error:.9g}")
    if abs(determinant - 1.0) > RT_MATRIX_ROTATION_TOLERANCE:
        raise ValueError(f"{label}旋转矩阵行列式不是+1：det={determinant:.9g}")
    return matrix.copy()


def derive_force_frame_matrix(sdk, toolset) -> np.ndarray:
    """使用 SDK 0.7.0 的 toolsetCalcPos 计算相对法兰的末端矩阵。"""
    utility = getattr(sdk, "utility", None)
    calculator = getattr(utility, "toolsetCalcPos", None)
    if calculator is None:
        raise RuntimeError("当前 SDK 未提供 utility.toolsetCalcPos；拒绝猜测或构造力控坐标矩阵。")
    calculated = calculator(toolset)  # 此接口没有 ec 参数；异常必须向上抛出。
    if not isinstance(calculated, (tuple, list)) or len(calculated) != 2:
        raise RuntimeError(
            "toolsetCalcPos 返回结构异常；本地 SDK 0.7.0 定义应为 (外部坐标矩阵, 末端坐标矩阵)，"
            f"实际类型={type(calculated).__name__}，值={calculated!r}"
        )
    return validate_transform_matrix(calculated[1], "toolsetCalcPos 末端矩阵")


def validate_load(load) -> tuple[float, list[float], list[float]]:
    """检查负载三个字段的长度、有限性和非负性。"""
    mass = float(load.mass)
    cog = np.asarray(list(load.cog), dtype=float)
    inertia = np.asarray(list(load.inertia), dtype=float)
    if not np.isfinite(mass) or mass < 0.0:
        raise ValueError(f"工具负载质量无效：{mass!r} kg")
    if cog.shape != (3,) or not np.isfinite(cog).all():
        raise ValueError(f"工具负载质心必须是3个有限米制数值，实际={cog.tolist()}")
    if inertia.shape != (3,) or not np.isfinite(inertia).all() or (inertia < 0.0).any():
        raise ValueError(f"工具负载惯量必须是3个有限非负 kg*m^2 数值，实际={inertia.tolist()}")
    if float(inertia.sum() - 2.0 * inertia.max()) < -1e-9:
        raise ValueError(f"工具负载惯量不满足物理主惯量三角关系，实际={inertia.tolist()} kg*m^2")
    return mass, cog.tolist(), inertia.tolist()


def validate_impedance_parameters() -> None:
    """依据本地 SDK 0.7.0 签名检查固定测试参数。"""
    stiffness = np.asarray(RT_CARTESIAN_STIFFNESS, dtype=float)
    wrench = np.asarray(RT_DESIRED_WRENCH, dtype=float)
    if stiffness.shape != (6,) or not np.isfinite(stiffness).all():
        raise ValueError("笛卡尔刚度必须是6个有限数值 [X,Y,Z,Rx,Ry,Rz]")
    if (stiffness[:3] < 0).any() or (stiffness[:3] > 3000).any():
        raise ValueError("平移刚度超出 SDK 范围 0..3000 N/m")
    if (stiffness[3:] < 0).any() or (stiffness[3:] > 300).any():
        raise ValueError("旋转刚度超出 SDK 范围 0..300 Nm/rad")
    if wrench.shape != (6,) or not np.isfinite(wrench).all():
        raise ValueError("笛卡尔期望力/力矩必须是6个有限数值")
    if (np.abs(wrench[:3]) > 60).any() or (np.abs(wrench[3:]) > 30).any():
        raise ValueError("期望力/力矩超出 SDK 范围：平移±60 N、旋转±30 Nm")
    if not 1.0 <= RT_FILTER_HZ <= 1000.0:
        raise ValueError("滤波频率超出 SDK 范围 1..1000 Hz")
    if not 0 <= RT_NETWORK_TOLERANCE_PERCENT <= 100:
        raise ValueError("RT 网络容差超出 SDK 范围 0..100%")
    if RT_MOVE_OFFSET_MM <= 0.0 or RT_MOVE_OFFSET_MM > RT_MAX_ACTUAL_DISPLACEMENT_MM:
        raise ValueError("目标位移必须为正且不超过实际位移软件上限")


def motion_fraction(elapsed_s: float) -> float:
    """保留原平滑往返曲线，返回0..1的归一化位置比例。"""
    elapsed = max(0.0, float(elapsed_s))
    move_out_start = RT_INITIAL_HOLD_S
    move_out_end = move_out_start + RT_MOVE_SEGMENT_S
    return_start = move_out_end + RT_OFFSET_HOLD_S
    return_end = return_start + RT_MOVE_SEGMENT_S
    if elapsed < move_out_start:
        return 0.0
    if elapsed < move_out_end:
        u = (elapsed - move_out_start) / RT_MOVE_SEGMENT_S
        return u * u * (3.0 - 2.0 * u)
    if elapsed < return_start:
        return 1.0
    if elapsed < return_end:
        u = (elapsed - return_start) / RT_MOVE_SEGMENT_S
        return 1.0 - u * u * (3.0 - 2.0 * u)
    return 0.0


def target_pose_for_elapsed(initial_pose, elapsed_s: float) -> np.ndarray:
    """生成目标矩阵并硬性限制指令位移不超过2mm目标。"""
    pose = np.asarray(initial_pose, dtype=float).reshape(-1)
    if pose.size != 16 or not np.isfinite(pose).all():
        raise ValueError("起始 TCP 位姿必须是16个有限数值")
    target = pose.copy()
    target[RT_AXIS_FLAT_INDEX[RT_MOVE_AXIS]] += RT_MOVE_OFFSET_MM / 1000.0 * motion_fraction(elapsed_s)
    target_delta_mm = float(np.linalg.norm((target.reshape(4, 4)[:3, 3] - pose.reshape(4, 4)[:3, 3]) * 1000.0))
    if not np.isfinite(target_delta_mm) or target_delta_mm > RT_MOVE_OFFSET_MM + 1e-9:
        raise RuntimeError(f"回调目标位移 {target_delta_mm:.6f} mm 超出目标上限 {RT_MOVE_OFFSET_MM:.3f} mm")
    return target


def check_actual_displacement(delta_xyz_mm, limit_mm: float = RT_MAX_ACTUAL_DISPLACEMENT_MM) -> float:
    """返回实际 TCP 三维偏移量；超过5mm立即报错。"""
    delta = np.asarray(delta_xyz_mm, dtype=float)
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError(f"实际 TCP 偏移必须是3个有限数值，实际={delta.tolist()}")
    distance = float(np.linalg.norm(delta))
    if distance > limit_mm:
        raise RuntimeError(f"实际 TCP 偏移 {distance:.3f} mm 超过软件上限 {limit_mm:.3f} mm")
    return distance


def configure_rt_impedance(rt, sdk, force_frame_matrix, load) -> None:
    """设置并逐项检查 RT 参数；此函数不会启动运动或循环。"""
    validate_impedance_parameters()
    checked_frame = validate_transform_matrix(force_frame_matrix, "RT 力控坐标系")
    validate_load(load)
    calls = (
        ("设置 RT 阻抗力控坐标系", lambda ec: rt.setFcCoor(checked_frame.reshape(-1).tolist(), sdk.FrameType.tool, ec)),
        ("设置实时笛卡尔刚度", lambda ec: rt.setCartesianImpedance(list(RT_CARTESIAN_STIFFNESS), ec)),
        ("设置实时控制负载", lambda ec: rt.setLoad(load, ec)),
        ("设置实时笛卡尔零期望力", lambda ec: rt.setCartesianImpedanceDesiredTorque(list(RT_DESIRED_WRENCH), ec)),
        ("设置实时滤波频率", lambda ec: rt.setFilterFrequency(RT_FILTER_HZ, RT_FILTER_HZ, RT_FILTER_HZ, ec)),
    )
    for label, call in calls:
        ec = {}
        call(ec)
        _check(ec, label)


def _state_vector(robot, field: str, size: int) -> list[float]:
    """使用 SDK 的向量接口读取一个实时状态字段。"""
    data = robot.sdk.PyTypeVectorDouble()
    result = robot.robot.getStateData(field, data, size)
    if result != 0:
        raise RuntimeError(f"读取实时状态字段 {field} 失败，SDK 返回={result}")
    values = np.asarray(list(data.content()), dtype=float)
    if values.size < size or not np.isfinite(values[:size]).all():
        raise RuntimeError(f"实时状态字段 {field} 数据异常：{values.tolist()}")
    return values[:size].tolist()


def _pose_matrix(robot) -> list[float]:
    # SDK 将 tcpPose_m 定义为基坐标系下按行优先排列的 4x4 位姿矩阵。
    return _state_vector(robot, robot.sdk.RtSupportedFields.tcpPose_m, 16)


def _print_state(robot, fc, elapsed: float, initial_pose: np.ndarray) -> None:
    pose = np.asarray(_pose_matrix(robot), dtype=float).reshape(4, 4)
    joints = _state_vector(robot, robot.sdk.RtSupportedFields.jointPos_m, 6)
    delta_mm = (pose[:3, 3] - initial_pose[:3, 3]) * 1000.0
    wrench = read_cartesian_wrench(robot, fc)
    wrench_text = (
        f"Fxyz(N)={np.round(wrench['force_n'], 2).tolist()} "
        f"Txyz(Nm)={np.round(wrench['torque_nm'], 3).tolist()} "
        f"读取耗时={wrench['read_duration_s']*1000:.1f}ms"
    )
    print(
        f"RT状态 t={elapsed:5.2f}s | TCP xyz(m)="
        f"{np.round(pose[:3, 3], 6).tolist()} | 相对起点Δxyz(mm)="
        f"{np.round(delta_mm, 3).tolist()} | 关节(rad)="
        f"{np.round(joints, 5).tolist()} | {wrench_text}",
        flush=True,
    )


def _wait_power_state(raw, sdk, expected, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_state = None
    while time.monotonic() < deadline:
        ec = {}
        last_state = raw.powerState(ec)
        _check(ec, "读取机器人上下电状态")
        if last_state == expected:
            return
        time.sleep(0.05)
    raise RuntimeError(f"{timeout_s:.1f}s 内未到达期望上下电状态 {expected}，当前={last_state}")


def drain_state_queue(raw, max_frames: int = RT_STATE_MAX_DRAIN_PER_POLL) -> tuple[int, bool]:
    """最多读取指定帧数，避免1ms持续状态流让清理循环卡住。"""
    drained = 0
    while drained < max_frames:
        if not raw.updateRobotState(timedelta(0)):
            return drained, False
        drained += 1
    return drained, True


def run_hardware_rt_test(rt_mode: str = "impedance") -> int:
    """经双重人工确认后执行 2 mm RT 往返测试；rt_mode=impedance|position。"""
    if rt_mode not in ("impedance", "position"):
        raise ValueError(f"rt_mode 只能是 impedance 或 position：{rt_mode!r}")
    validate_impedance_parameters()
    rt_mode_label = (
        "笛卡尔阻抗 cartesianImpedance" if rt_mode == "impedance"
        else "笛卡尔位置 cartesianPosition（对照实验）"
    )
    print("=" * 76)
    print(f"assembly2：SR3 实时 2 mm 往返实机测试（模式={rt_mode_label}）")
    print("不执行下压、XY搜索、J6旋转、夹爪动作或自动装配。")
    print("确认控制器安全限位、碰撞保护及急停可用；传感器校准时工具须静止且无接触。")
    print("5 mm 软件监视不能替代控制器安全功能。")
    print(
        f"沿基座 {RT_MOVE_AXIS.upper()} 方向目标位移=+{RT_MOVE_OFFSET_MM:.1f} mm，"
        f"实际位移软件边界={RT_MAX_ACTUAL_DISPLACEMENT_MM:.1f} mm。"
    )
    print(
        f"流程：起点保持 {RT_INITIAL_HOLD_S:.1f}s → 平滑移出 {RT_MOVE_SEGMENT_S:.1f}s → "
        f"停留 {RT_OFFSET_HOLD_S:.1f}s → 平滑返回 {RT_MOVE_SEGMENT_S:.1f}s → "
        f"终点保持 {RT_FINAL_HOLD_S:.1f}s；总计 {RT_TEST_DURATION_S:.1f}s。"
    )
    print("实机模式会切换操作/运动模式并上电。先核对当前 RobotAssist TCP 与完整工具负载。")
    answer = input("确认以上条件后按回车开始；输入 q 取消：").strip().lower()
    if answer == "q":
        print("已取消；没有连接机器人或改变状态。")
        return 2

    sdk = _load_sdk()
    raw = None
    reader = None
    rt = None
    loop_start_attempted = False
    move_start_attempted = False
    state_receiver_attempted = False
    power_enable_attempted = False
    automatic_mode_attempted = False
    motion_mode_attempted = False
    connected = False
    try:
        raw = sdk.xMateRobot(config.ROBOT_IP, config.LOCAL_IP)
        ec = {}
        raw.connectToRobot(ec)
        _check(ec, "连接 SR3")
        connected = True
        reader = SimpleNamespace(sdk=sdk, robot=raw)
        print(f"已连接 SR3：robot_ip={config.ROBOT_IP}, local_ip={config.LOCAL_IP}")

        # 所有可提前发现的配置问题必须在切模式、上电之前拒绝。
        ec = {}
        toolset = raw.toolset(ec)
        _check(ec, "读取 RobotAssist 工具组")
        end = toolset.end
        load = toolset.load
        force_frame_matrix = derive_force_frame_matrix(sdk, toolset)
        mass, cog, inertia = validate_load(load)
        print(f"RobotAssist end.trans(m)={list(end.trans)!r}; end.rpy(rad)={list(end.rpy)!r}", flush=True)
        print(f"toolsetCalcPos 末端矩阵(row-major,m)={force_frame_matrix.reshape(4, 4).tolist()}", flush=True)
        print(f"工具负载：mass={mass:.6f} kg，cog(m)={cog}，inertia(kg*m^2)={inertia}", flush=True)
        print(f"负载质心距法兰={np.linalg.norm(cog):.3f} m；惯量三角关系检查通过。", flush=True)
        print("当前活动 Toolset 将原样读取使用；程序不会调用 setToolset，也不会改 RobotAssist 配置。", flush=True)
        print("请确认 TCP 对应实际 AG95 末端，负载覆盖夹爪、转接件及当前夹持物。", flush=True)

        # 保持 RobotAssist 活动工具/负载配置不变；仅标定传感器零点。
        ec = {}
        print("阶段 1/8：标定力传感器……", flush=True)
        raw.calibrateForceSensor(True, 0, ec)
        _check(ec, "实时阻抗测试前标定力传感器")
        print("已提交力传感器标定；等待 0.20 秒。", flush=True)
        time.sleep(0.20)

        # 先NRT准备并上电；网络阈值必须在切入RT之前设置。
        print("阶段 2/8：设置自动操作模式……", flush=True)
        automatic_mode_attempted = True
        ec = {}
        raw.setOperateMode(sdk.OperateMode.automatic, ec)
        _check(ec, "切换 SR3 自动模式")
        print("阶段 3/8：切入 NRT 并上电……", flush=True)
        motion_mode_attempted = True
        ec = {}
        raw.setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, ec)
        _check(ec, "切换到 NRT 模式")
        power_enable_attempted = True
        ec = {}
        raw.setPowerState(True, ec)
        _check(ec, "NRT 阶段上电")
        _wait_power_state(raw, sdk, sdk.PowerState.on)
        print("NRT上电状态已确认。", flush=True)
        print(f"阶段 4/8：设置实时网络容差={RT_NETWORK_TOLERANCE_PERCENT}%（SDK允许0..100%；Windows建议≥60%）……", flush=True)
        ec = {}
        raw.setRtNetworkTolerance(RT_NETWORK_TOLERANCE_PERCENT, ec)
        _check(ec, "设置 RT 网络容差")
        print("阶段 5/8：切换到实时控制模式……", flush=True)
        motion_mode_attempted = True
        ec = {}
        raw.setMotionControlMode(sdk.MotionControlMode.RtCommandMode, ec)
        _check(ec, "切换到 SR3 实时控制模式")
        print("实时控制模式切换完成。", flush=True)
        print(
            "阶段 6/8：保留切换 RT 前已确认的自动模式和上电状态；不在 RT 模式重复切模式/上电。",
            flush=True,
        )

        rt = raw.getRtMotionController()
        if hasattr(rt, "lock"):
            rt = rt.lock()
        if rt is None:
            raise RuntimeError("SDK 未返回实时运动控制器。")
        fc = raw.forceControl()

        print("阶段 7/8：设置力控坐标系、刚度、负载、期望力和滤波……", flush=True)
        # 该矩阵由 SDK toolsetCalcPos 依据当前 Toolset 计算，并已严格验证。
        # 所有设置成功之前绝不调用 startMove/startLoop。
        if rt_mode == "impedance":
            configure_rt_impedance(rt, sdk, force_frame_matrix, load)
            print(
                "RT 力控坐标系已设置：FrameType.tool；输入矩阵来自 toolsetCalcPos(toolset)[1]。",
                flush=True,
            )
        else:
            # cartesianPosition 只用负载做重力补偿；不设置力控坐标系/刚度/期望力/滤波。
            ec = {}
            rt.setLoad(load, ec)
            _check(ec, "设置实时控制负载")
            print(
                "RT 位置模式：跳过力控坐标系、刚度、期望力与滤波设置，仅设置负载。",
                flush=True,
            )
        fields = [sdk.RtSupportedFields.tcpPose_m, sdk.RtSupportedFields.jointPos_m]
        print(
            f"阶段 8/8：启动实时状态接收；周期={RT_STATE_PERIOD_MS} ms，字段={fields}……",
            flush=True,
        )
        print(
            "提示：SDK 此接口会等待控制器首帧，最长约 3 秒；若这里失败，问题发生在状态流建立阶段，尚未启动 RT 运动循环。",
            flush=True,
        )
        state_receiver_attempted = True
        try:
            raw.startReceiveRobotState(timedelta(milliseconds=RT_STATE_PERIOD_MS), fields)
        except Exception as exc:
            raise RuntimeError(
                "启动实时状态接收失败：SDK 在等待首帧时超时。请检查 RobotAssist 实时控制网络配置、"
                f"实时网卡与机器人网线连接；当前 robot_ip={config.ROBOT_IP}, local_ip={config.LOCAL_IP}。"
                f"原始错误：{type(exc).__name__}: {exc}"
            ) from exc
        print("实时状态首帧已收到；清理首帧之前积压的状态数据……", flush=True)
        # 状态流持续到达时队列可能始终非空。排出上限后读取最后一帧，不能把持续流误判为故障。
        drained, drain_limit_reached = drain_state_queue(raw)
        suffix = "，达到每轮读取上限，采用当前最新已读状态" if drain_limit_reached else ""
        print(f"状态队列读取完成（排出{drained}帧{suffix}），读取起始 TCP 和关节状态……", flush=True)
        initial_pose = np.asarray(_pose_matrix(reader), dtype=float)
        if initial_pose.shape != (16,):
            raise RuntimeError(f"起始TCP矩阵长度错误：{initial_pose.shape}")
        initial_matrix = initial_pose.reshape(4, 4)
        initial_joints = _state_vector(reader, sdk.RtSupportedFields.jointPos_m, 6)
        print(f"实时模式起始TCP矩阵(row-major)={np.round(initial_matrix, 6).tolist()}")
        print(f"实时模式起始关节(rad)={np.round(initial_joints, 6).tolist()}")

        started_at = time.monotonic()
        callback_calls = 0
        callback_last_at_rel: float | None = None
        callback_gap_sum_s = 0.0
        callback_max_gap_s = 0.0
        commanded_peak_x_delta_mm = 0.0
        last_commanded_x_delta_mm = 0.0
        callback_failures: list[BaseException] = []
        trajectory_finished = threading.Event()
        last_valid_pose = initial_pose.copy()
        def callback():
            nonlocal callback_calls, commanded_peak_x_delta_mm, last_commanded_x_delta_mm
            nonlocal callback_last_at_rel, callback_gap_sum_s, callback_max_gap_s
            try:
                now_cb = time.monotonic()
                callback_calls += 1
                if callback_last_at_rel is not None:
                    gap = now_cb - callback_last_at_rel
                    callback_gap_sum_s += gap
                    if gap > callback_max_gap_s:
                        callback_max_gap_s = gap
                callback_last_at_rel = now_cb
                elapsed = now_cb - started_at
                target_pose = target_pose_for_elapsed(initial_pose, elapsed)
                last_commanded_x_delta_mm = float(
                    (target_pose[RT_AXIS_FLAT_INDEX[RT_MOVE_AXIS]]
                     - initial_pose[RT_AXIS_FLAT_INDEX[RT_MOVE_AXIS]]) * 1000.0
                )
                commanded_peak_x_delta_mm = max(commanded_peak_x_delta_mm, last_commanded_x_delta_mm)
                command = sdk.CartesianPosition()
                command.pos = target_pose.tolist()
                last_valid_pose[:] = target_pose
                if elapsed >= RT_TEST_DURATION_S:
                    command.setFinished()
                    trajectory_finished.set()
                return command
            except Exception as exc:  # 不让 Python 异常穿过 SDK 的原生回调边界。
                callback_failures.append(exc)
                fallback = sdk.CartesianPosition()
                fallback.pos = last_valid_pose.tolist()
                fallback.setFinished()
                trajectory_finished.set()
                return fallback

        rt.setControlLoopCar(callback, 0, False)
        move_start_attempted = True
        rt_mode_enum = (
            sdk.RtControllerMode.cartesianImpedance if rt_mode == "impedance"
            else sdk.RtControllerMode.cartesianPosition
        )
        rt.startMove(rt_mode_enum)
        loop_start_attempted = True
        rt.startLoop(False)
        print(f"实时循环已启动（{rt_mode_label}）；下方状态由 SDK 实时状态队列读取。", flush=True)

        next_log = started_at
        max_actual_displacement_mm = 0.0
        actual_peak_x_delta_mm = 0.0
        last_state_received_at = time.monotonic()
        finish_observed_at = None
        while True:
            now = time.monotonic()
            try:
                drained, _ = drain_state_queue(raw)
                if drained:
                    last_state_received_at = time.monotonic()
            except Exception as exc:
                raise RuntimeError(f"实时状态流异常，停止测试：{type(exc).__name__}: {exc}") from exc
            if time.monotonic() - last_state_received_at > RT_STATE_STALE_TIMEOUT_S:
                raise RuntimeError(
                    f"实时状态数据超过 {RT_STATE_STALE_TIMEOUT_S:.2f}s 未更新；停止测试，避免使用陈旧位姿。"
                )
            if callback_failures:
                raise RuntimeError(f"RT 回调异常，已请求结束回调：{callback_failures[0]!r}")
            if hasattr(rt, "hasMotionError") and rt.hasMotionError():
                raise RuntimeError("SDK 报告 RT 控制器存在运动错误；停止测试。")
            current_pose = np.asarray(_pose_matrix(reader), dtype=float).reshape(4, 4)
            actual_delta_mm = (current_pose[:3, 3] - initial_matrix[:3, 3]) * 1000.0
            actual_displacement_mm = check_actual_displacement(actual_delta_mm)
            max_actual_displacement_mm = max(max_actual_displacement_mm, actual_displacement_mm)
            actual_peak_x_delta_mm = max(
                actual_peak_x_delta_mm,
                float(actual_delta_mm[RT_AXIS_XYZ_INDEX[RT_MOVE_AXIS]]),
            )
            if now >= next_log:
                _print_state(reader, fc, now - started_at, initial_matrix)
                next_log = now + RT_TEST_LOG_INTERVAL_S
            if trajectory_finished.is_set():
                if finish_observed_at is None:
                    finish_observed_at = now
                elif now - finish_observed_at >= 0.10:
                    break
            elif now - started_at > RT_TEST_DURATION_S + RT_FINISH_TIMEOUT_S:
                raise RuntimeError("RT 回调未在期望时间内报告轨迹完成；停止测试。")
            time.sleep(0.005)

        final_delta_mm = (current_pose[:3, 3] - initial_matrix[:3, 3]) * 1000.0
        final_error_mm = float(np.linalg.norm(final_delta_mm))
        callback_avg_gap_ms = (
            callback_gap_sum_s / (callback_calls - 1) * 1000.0 if callback_calls > 1 else float("nan")
        )
        print(
            f"轨迹验收数据（基座 {RT_MOVE_AXIS.upper()} 轴）：回调命令最大偏移={commanded_peak_x_delta_mm:.3f} mm，"
            f"实测最大偏移={actual_peak_x_delta_mm:.3f} mm，"
            f"最终XYZ偏差={final_error_mm:.3f} mm；"
            f"回调次数={callback_calls}，平均间隔={callback_avg_gap_ms:.3f} ms，"
            f"最大间隔={callback_max_gap_s*1000:.3f} ms。",
            flush=True,
        )
        if commanded_peak_x_delta_mm < RT_MOVE_OFFSET_MM - 1e-6:
            raise RuntimeError(
                f"回调没有生成完整的 {RT_MOVE_OFFSET_MM:.1f} mm {RT_MOVE_AXIS.upper()} 目标，"
                f"命令峰值={commanded_peak_x_delta_mm:.3f} mm。"
            )
        if actual_peak_x_delta_mm < RT_MOVE_OFFSET_MM - RT_MOVE_POSITION_TOLERANCE_MM:
            raise RuntimeError(
                f"实测{RT_MOVE_AXIS.upper()}位移不足：目标={RT_MOVE_OFFSET_MM:.1f} mm，"
                f"最小验收={RT_MOVE_OFFSET_MM - RT_MOVE_POSITION_TOLERANCE_MM:.1f} mm，"
                f"实测峰值={actual_peak_x_delta_mm:.3f} mm。"
            )
        if final_error_mm > RT_MOVE_POSITION_TOLERANCE_MM:
            raise RuntimeError(
                f"轨迹完成后末端未回到起点容差内：偏差={final_error_mm:.3f} mm"
                f"（容差{RT_MOVE_POSITION_TOLERANCE_MM:.1f} mm）。"
            )

        print(
            f"阶段结束：实际最大偏移={max_actual_displacement_mm:.3f} mm，"
            f"命令最后X偏移={last_commanded_x_delta_mm:.3f} mm，"
            f"结束位姿偏差={final_error_mm:.3f} mm。",
            flush=True,
        )
        return 0
    except KeyboardInterrupt:
        print("收到 Ctrl+C；开始停止实时控制。", flush=True)
        return 130
    except Exception as exc:
        print(f"实时阻抗检查失败：{type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        print(
            "清理状态："
            f"运动已请求启动={move_start_attempted}，"
            f"循环已请求启动={loop_start_attempted}，"
            f"状态接收已请求启动={state_receiver_attempted}，"
            f"已请求上电={power_enable_attempted}，"
            f"已请求自动模式={automatic_mode_attempted}，"
            f"已请求切换运动模式={motion_mode_attempted}。",
            flush=True,
        )
        # SDK 0.7.0 要求用 stopMove 停止机器人运动，用 stopLoop 停止调度任务。
        if rt is not None and move_start_attempted:
            try:
                rt.stopMove()
                print("已调用 RT stopMove()。", flush=True)
            except Exception as exc:
                print(f"RT stopMove 失败：{exc}；请查看控制器状态并准备急停。", flush=True)
        if rt is not None and loop_start_attempted:
            try:
                rt.stopLoop()
                print("已调用 RT stopLoop()。", flush=True)
            except Exception as exc:
                print(f"RT stopLoop 失败：{exc}", flush=True)
        if state_receiver_attempted and raw is not None and connected:
            try:
                raw.stopReceiveRobotState()
                print("已停止实时状态接收。", flush=True)
            except Exception as exc:
                print(f"停止实时状态接收失败：{exc}", flush=True)
        if raw is not None and connected:
            if power_enable_attempted:
                try:
                    ec = {}
                    raw.setPowerState(False, ec)
                    _check(ec, "RT 测试后下电")
                    _wait_power_state(raw, sdk, sdk.PowerState.off)
                    print("已确认机器人下电。", flush=True)
                except Exception as exc:
                    print(f"RT 清理下电失败：{exc}", flush=True)
            if automatic_mode_attempted:
                try:
                    ec = {}
                    raw.setOperateMode(sdk.OperateMode.manual, ec)
                    _check(ec, "RT 测试后切回手动模式")
                    print("已切回手动操作模式。", flush=True)
                except Exception as exc:
                    print(f"RT 清理切回手动模式失败：{exc}", flush=True)
            if motion_mode_attempted:
                try:
                    ec = {}
                    raw.setMotionControlMode(sdk.MotionControlMode.Idle, ec)
                    _check(ec, "RT 测试后切回空闲运动模式")
                    print("已切回 Idle 运动控制模式。", flush=True)
                except Exception as exc:
                    print(f"RT 清理切回空闲模式失败：{exc}", flush=True)
            try:
                raw.disconnectFromRobot({})
                print("已断开 SR3 连接。", flush=True)
            except Exception as exc:
                print(f"断开 SR3 连接时出错：{exc}", flush=True)


def _diagnose_matrix(label: str, value) -> np.ndarray | None:
    """打印并检查齐次变换矩阵；只报告异常，不做修复。"""
    print(f"\n--- {label} ---", flush=True)
    try:
        raw_values = np.asarray(value, dtype=float).reshape(-1)
    except Exception as exc:
        print(f"无法转换为数值数组：{type(exc).__name__}: {exc}", flush=True)
        print(f"原始内容：{value!r}", flush=True)
        return None

    print(f"原始完整内容={value!r}", flush=True)
    print(f"元素数量={raw_values.size}", flush=True)
    if raw_values.size != 16:
        print("检查结果：失败，矩阵必须正好有 16 个元素。", flush=True)
        return None

    matrix = raw_values.reshape(4, 4)
    finite = bool(np.isfinite(raw_values).all())
    print(f"4×4 行优先矩阵=\n{np.array2string(matrix, precision=12, suppress_small=False)}", flush=True)
    print(f"有限数检查={'通过' if finite else '失败'}", flush=True)
    last_row_ok = bool(finite and np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8, rtol=0.0))
    print(
        f"最后一行检查={'通过' if last_row_ok else '失败'}；"
        f"实际={matrix[3].tolist()}，期望=[0, 0, 0, 1]，容差=1e-8",
        flush=True,
    )
    rotation = matrix[:3, :3]
    orthogonality_error = float(np.linalg.norm(rotation.T @ rotation - np.eye(3), ord="fro")) if finite else float("nan")
    determinant = float(np.linalg.det(rotation)) if finite else float("nan")
    rotation_ok = bool(finite and orthogonality_error <= 1e-6 and abs(determinant - 1.0) <= 1e-6)
    print(
        f"旋转正交性 Frobenius误差={orthogonality_error:.12g}（阈值1e-6）；"
        f"det(R)={determinant:.12g}（与+1误差阈值1e-6）；"
        f"旋转检查={'通过' if rotation_ok else '失败'}",
        flush=True,
    )
    print(f"矩阵总体检查={'通过' if finite and last_row_ok and rotation_ok else '失败'}", flush=True)
    return matrix


def run_toolset_diagnostics() -> int:
    """只读检查当前 RobotAssist 工具坐标、负载和 SDK；绝不切模式或运动。"""
    print("=" * 76)
    print("assembly2：Toolset.end 与 SDK 版本只读诊断")
    print("本次只连接并读取信息；不标定、不切换模式、不上/下电、不启动 RT、不下发运动。")
    print(f"目标机器人={config.ROBOT_IP}；本机网卡={config.LOCAL_IP}")
    print("按回车开始只读查询；Ctrl+C 退出：", flush=True)
    input()

    sdk = _load_sdk()
    robot = None
    connected = False
    try:
        print(f"本机 Python SDK 模块路径={getattr(sdk, '__file__', '<unknown>')}", flush=True)
        try:
            print(f"xCore Python SDK 版本={sdk.BaseRobot.sdkVersion()}", flush=True)
        except Exception as exc:
            print(f"SDK 版本查询失败：{type(exc).__name__}: {exc}", flush=True)

        robot = sdk.xMateRobot(config.ROBOT_IP, config.LOCAL_IP)
        ec = {}
        robot.connectToRobot(ec)
        _check(ec, "只读诊断连接 SR3")
        connected = True
        print("SR3 已连接；后续仅调用读取接口。", flush=True)

        ec = {}
        toolset = robot.toolset(ec)
        _check(ec, "读取 RobotAssist 当前工具组")
        end = toolset.end
        print("\n--- RobotAssist 当前末端工具坐标 ---", flush=True)
        print(f"toolset.end.trans={list(end.trans)!r}", flush=True)
        print(f"toolset.end.rpy={list(end.rpy)!r}", flush=True)
        end_matrix = _diagnose_matrix("toolset.end.pos", list(end.pos))

        load = toolset.load
        print("\n--- RobotAssist 当前负载 ---", flush=True)
        print(f"质量 mass={load.mass!r} kg", flush=True)
        print(f"质心 cog={list(load.cog)!r} m", flush=True)
        print(f"惯量 inertia={list(load.inertia)!r} kg*m^2", flush=True)
        load_ok = True
        try:
            mass, cog, inertia = validate_load(load)
            print(f"负载字段检查=通过；mass={mass:.6f} kg，cog={cog} m，inertia={inertia} kg*m^2", flush=True)
        except Exception as exc:
            load_ok = False
            print(f"负载字段检查=失败：{type(exc).__name__}: {exc}", flush=True)

        print("\n--- SDK toolsetCalcPos 对照 ---", flush=True)
        calc = getattr(getattr(sdk, "utility", None), "toolsetCalcPos", None)
        calculated_ok = False
        if calc is None:
            print("当前导入的 SDK 未提供 utility.toolsetCalcPos。", flush=True)
        else:
            try:
                calculated = calc(toolset)
                print(f"toolsetCalcPos 返回类型={type(calculated).__name__}", flush=True)
                print(f"toolsetCalcPos 原始返回={calculated!r}", flush=True)
                if isinstance(calculated, (tuple, list)) and len(calculated) >= 2:
                    calc_end = _diagnose_matrix("toolsetCalcPos 返回的末端矩阵（返回值第 2 项）", calculated[1])
                    if calc_end is not None:
                        try:
                            validate_transform_matrix(calc_end, "toolsetCalcPos 末端矩阵")
                            calculated_ok = True
                        except Exception as exc:
                            print(f"SDK计算矩阵严格校验失败：{type(exc).__name__}: {exc}", flush=True)
                    if end_matrix is not None and calc_end is not None and calc_end.shape == end_matrix.shape:
                        diff = calc_end - end_matrix
                        print(
                            f"与 toolset.end.pos 对比：最大绝对差={np.max(np.abs(diff)):.12g}，"
                            f"Frobenius差={np.linalg.norm(diff, ord='fro'):.12g}",
                            flush=True,
                        )
                    else:
                        print("对照失败：返回值第 2 项无法解释为 16 元素末端变换矩阵。", flush=True)
                else:
                    print("对照失败：toolsetCalcPos 返回值不是预期的 (ref, end) 二元结构。", flush=True)
            except Exception as exc:
                print(f"toolsetCalcPos 调用失败：{type(exc).__name__}: {exc}", flush=True)

        print("\n--- 诊断结论提示 ---", flush=True)
        print("SDK 的 Toolset.end 文档定义为末端坐标系相对法兰的变换。", flush=True)
        print("矩阵数值检查通过只说明它是合法齐次刚体变换；仍需看 toolsetCalcPos 是否一致，以及 setFcCoor 对该输入的运行时接受情况。", flush=True)
        end_translation = np.asarray(list(end.trans), dtype=float)
        end_rpy = np.asarray(list(end.rpy), dtype=float)
        plausible_config = bool(
            end_translation.shape == (3,) and end_rpy.shape == (3,)
            and np.isfinite(end_translation).all() and np.isfinite(end_rpy).all()
            and (np.linalg.norm(end_translation) > 1e-6 or np.linalg.norm(end_rpy) > 1e-6)
        )
        if not plausible_config:
            print("人工核对项：末端偏移和旋转均为零；这可能是有效法兰 TCP，也可能表示 AG95 工具 TCP 尚未录入。SDK 无法从外观判断，须在 RobotAssist 对照实际工具定义。", flush=True)
        if not calculated_ok or not load_ok:
            return 1
        return 0
    except KeyboardInterrupt:
        print("收到 Ctrl+C；结束只读诊断。", flush=True)
        return 130
    except Exception as exc:
        print(f"只读诊断失败：{type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        if connected and robot is not None:
            try:
                robot.disconnectFromRobot({})
                print("已断开只读诊断连接。", flush=True)
            except Exception as exc:
                print(f"断开诊断连接失败：{type(exc).__name__}: {exc}", flush=True)


def run_offline_checks() -> int:
    """不连接机器人，验证 SDK 矩阵计算、轨迹和软件边界。"""
    print("assembly2：离线校验；不会连接机器人或发送控制命令。", flush=True)
    sdk = _load_sdk()
    print(f"SDK 模块路径={getattr(sdk, '__file__', '<unknown>')}", flush=True)
    try:
        print(f"xCore Python SDK 版本={sdk.BaseRobot.sdkVersion()}", flush=True)
    except Exception as exc:
        print(f"SDK 版本查询失败：{type(exc).__name__}: {exc}", flush=True)

    checks = 0
    identity = np.eye(4, dtype=float)
    validate_transform_matrix(identity.reshape(-1))
    checks += 1
    invalids = (
        np.zeros(16),
        [0.0] * 15,
        [float("nan")] + [0.0] * 15,
        np.diag([1.0, 1.0, -1.0, 1.0]).reshape(-1),
        np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]], dtype=float).reshape(-1),
    )
    for candidate in invalids:
        try:
            validate_transform_matrix(candidate)
        except ValueError:
            checks += 1
        else:
            raise AssertionError(f"非法矩阵未被拒绝：{candidate!r}")

    # 使用真正的 SDK 工具组计算器；只在内存中构造对象，不连接控制器。
    synthetic = sdk.Toolset()
    synthetic.end = sdk.Frame([0.012, -0.003, 0.145], [0.0, 0.0, 0.0])
    sdk_end = derive_force_frame_matrix(sdk, synthetic)
    if not np.allclose(sdk_end[:3, 3], [0.012, -0.003, 0.145], atol=1e-9, rtol=0.0):
        raise AssertionError(f"toolsetCalcPos 平移结果异常：{sdk_end[:3, 3].tolist()}")
    checks += 1

    validate_impedance_parameters()
    checks += 1
    start = identity.reshape(-1).copy()
    for elapsed, expected in ((0.0, 0.0), (1.0, 0.0), (1.75, 0.5), (2.5, 1.0), (2.75, 1.0), (3.75, 0.5), (4.5, 0.0), (5.5, 0.0)):
        fraction = motion_fraction(elapsed)
        if abs(fraction - expected) > 1e-12:
            raise AssertionError(f"轨迹比例错误：t={elapsed}, got={fraction}, expected={expected}")
        pose_flat = target_pose_for_elapsed(start, elapsed)
        dx_mm = (pose_flat[RT_AXIS_FLAT_INDEX[RT_MOVE_AXIS]]
                 - identity.reshape(-1)[RT_AXIS_FLAT_INDEX[RT_MOVE_AXIS]]) * 1000.0
        if abs(dx_mm - RT_MOVE_OFFSET_MM * expected) > 1e-9:
            raise AssertionError(f"轨迹目标位移错误：t={elapsed}, dx={dx_mm} mm")
        checks += 1
    if abs(motion_fraction(RT_INITIAL_HOLD_S + RT_MOVE_SEGMENT_S / 2) - 0.5) > 1e-12:
        raise AssertionError("平滑曲线中点不为50%")
    checks += 1
    check_actual_displacement([3.0, 4.0, 0.0])
    checks += 1
    try:
        check_actual_displacement([5.001, 0.0, 0.0])
    except RuntimeError:
        checks += 1
    else:
        raise AssertionError("超过5mm的实际位移未触发保护")

    class _ContinuousStateStream:
        def __init__(self):
            self.reads = 0

        def updateRobotState(self, _timeout):
            self.reads += 1
            return 1

    continuous_stream = _ContinuousStateStream()
    drained, limit_reached = drain_state_queue(continuous_stream, max_frames=7)
    if drained != 7 or not limit_reached or continuous_stream.reads != 7:
        raise AssertionError("持续状态流没有按帧数上限退出")
    checks += 1

    # 配置失败必须在参数准备阶段报错；准备函数不包含 startMove/startLoop。
    class _FakeRt:
        def __init__(self):
            self.calls = []
            self.motion_started = False

        def setFcCoor(self, matrix, frame_type, ec):
            self.calls.append("setFcCoor")
            ec["ec"] = 260
            ec["message"] = "synthetic test failure"

        def startMove(self, *_args):
            self.motion_started = True

        def startLoop(self, *_args):
            self.motion_started = True

    fake = _FakeRt()
    class _FakeSdk:
        FrameType = sdk.FrameType

    synthetic.load = sdk.Load(0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    try:
        configure_rt_impedance(fake, _FakeSdk, identity.reshape(-1), synthetic.load)
    except RuntimeError:
        if fake.motion_started:
            raise AssertionError("RT 参数设置失败后仍启动了运动循环")
        checks += 1
    else:
        raise AssertionError("RT 参数设置失败未中止")

    print(f"离线校验全部通过：{checks} 项。包含 SDK 矩阵计算、合法/非法矩阵、轨迹、2mm目标、5mm边界和初始化失败不启动运动。", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("diagnose", "offline", "hardware"), default="hardware",
                        help="默认运行RT实机往返测试并等待回车确认；可选diagnose只读或offline离线检查。")
    parser.add_argument("--rt-mode", choices=("impedance", "position"), default="impedance",
                        help="实机 RT 控制模式：impedance=cartesianImpedance（默认），position=cartesianPosition（对照）。")
    parser.add_argument("--offset-mm", type=float, default=None,
                        help="覆盖目标偏移（mm，0..5）。默认 2。用于测试更大弹簧力。")
    parser.add_argument("--axis", choices=("x", "y", "z"), default="x",
                        help="目标偏移/验收方向（基座系，默认 x）。用 z 可区分摩擦与下方受阻。")
    parser.add_argument("--desired-fx", type=float, default=None,
                        help="覆盖笛卡尔期望力 X 分量（N，-60..60）。默认 0。用于测试阻抗期望力通道。")
    parser.add_argument("--dry-run", action="store_true", help="兼容旧入口：等同离线检查。")
    args = parser.parse_args()
    global RT_MOVE_OFFSET_MM, RT_DESIRED_WRENCH, RT_MOVE_AXIS
    if args.offset_mm is not None:
        RT_MOVE_OFFSET_MM = float(args.offset_mm)
    if args.desired_fx is not None:
        RT_DESIRED_WRENCH = (float(args.desired_fx), 0.0, 0.0, 0.0, 0.0, 0.0)
    RT_MOVE_AXIS = args.axis
    if args.dry_run:
        return run_offline_checks()
    if args.mode == "offline":
        return run_offline_checks()
    if args.mode == "hardware":
        return run_hardware_rt_test(rt_mode=args.rt_mode)
    return run_toolset_diagnostics()


if __name__ == "__main__":
    raise SystemExit(main())
