# -*- coding: utf-8 -*-
"""Standalone SR3 force-guided Z descent and J6 search cycle.

Only depends on the Python standard library and the vendor xCore SDK. It does
not import this project's assembly/force-cycle modules.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path


# Connection and process parameters, copied from the current project settings.
ROBOT_IP = "192.168.2.160"
LOCAL_IP = "192.168.2.199"
SDK_DIR = Path(__file__).resolve().parent.parent / "repo" / "xcoresdk_python-v0.7.0" / "Release" / "windows"

DOWNWARD_FORCE_N = 0.0
CONTACT_FORCE_N = 30.0
MAX_WRENCH_N = 30.0
DESCENT_DISTANCE_MM = 60.0
DESCENT_SPEED_MM_S = 10.0
J6_SPEED_PERCENT = 5.0
J6_ROTATION_DEG = -1.0  # -1 means travel toward the configured-direction soft limit.
J6_DIRECTION = 1
J6_LIMIT_MARGIN_DEG = 5.0
FORCE_DROP_DELTA_N = 20.0
LOW_FORCE_N = 2.5
LOW_FORCE_HOLD_S = 0.3
DROP_CONFIRM_SAMPLES = 2
LATERAL_STIFFNESS_N_M = 500.0
VERTICAL_STIFFNESS_N_M = 500.0
ROTATIONAL_STIFFNESS_NM_RAD = 100.0
POLL_INTERVAL_S = 0.05
MOTION_TIMEOUT_S = 120.0
JOINT_SPEED_PERCENT = 5.0


def load_sdk():
    if not SDK_DIR.is_dir():
        raise FileNotFoundError(f"SDK 目录不存在：{SDK_DIR}")
    dll_handle = os.add_dll_directory(str(SDK_DIR)) if hasattr(os, "add_dll_directory") else None
    if str(SDK_DIR) not in sys.path:
        sys.path.insert(0, str(SDK_DIR))
    import xCoreSDK_python as sdk  # type: ignore
    load_sdk.dll_handle = dll_handle
    return sdk


load_sdk.dll_handle = None


def check(ec, operation):
    code = ec.get("ec", ec.get("val", ec.get("value", 0)))
    if code != 0:
        raise RuntimeError(
            f"{operation}失败：错误码={code}，信息={ec.get('message', '')}"
        )


def call(robot_method, operation, *args):
    ec = {}
    result = robot_method(*args, ec)
    check(ec, operation)
    return result


def read_tool_load(robot, sdk):
    toolset = call(robot.toolset, "读取当前工具组")
    load = getattr(toolset, "load", None)
    if load is None:
        raise RuntimeError("当前 RobotAssist 工具组没有负载对象。")
    mass = float(load.mass)
    cog = [float(value) for value in load.cog]
    inertia = [float(value) for value in load.inertia]
    if len(cog) != 3 or len(inertia) != 3:
        raise RuntimeError(f"工具负载数据格式异常：mass={mass}, cog={cog}, inertia={inertia}")
    if not math.isfinite(mass) or mass < 0 or not all(map(math.isfinite, cog + inertia)):
        raise RuntimeError(f"工具负载含无效值：mass={mass}, cog={cog}, inertia={inertia}")
    print(
        f"RobotAssist 工具负载：质量={mass:.6f} kg，质心={cog} m，惯量={inertia} kg·m²",
        flush=True,
    )
    call(robot.setToolset, "应用当前工具/负载参数", toolset)
    return load


def calibrate_force_sensor(robot, sdk):
    load = read_tool_load(robot, sdk)
    call(robot.calibrateForceSensor, "全轴力传感器标定", True, 0)
    # The vendor SDK documents this command as asynchronous, approximately 100 ms.
    time.sleep(0.15)
    print("全轴力传感器标定完成。", flush=True)
    return load


def read_pose(robot, sdk):
    # The SR3 base frame is configured upright (0, 0, 0), so its base XYZ
    # and the SDK world XYZ used for force control coincide in this project.
    pose = call(robot.posture, "读取法兰基座位姿", sdk.CoordinateType.flangeInBase)
    values = [float(value) for value in pose]
    if len(values) != 6 or not all(map(math.isfinite, values)):
        raise RuntimeError(f"末端位姿无效：{values}")
    return values


def read_joints(robot):
    values = [float(value) for value in call(robot.jointPos, "读取关节角度")]
    if len(values) < 6 or not all(map(math.isfinite, values[:6])):
        raise RuntimeError(f"关节角度无效：{values}")
    return values


def read_world_fz(robot, fc, sdk):
    joint = sdk.PyTypeVectorDouble()
    external = sdk.PyTypeVectorDouble()
    torque = sdk.PyTypeVectorDouble()
    force = sdk.PyTypeVectorDouble()
    ec = {}
    fc.getEndTorque(sdk.FrameType.world, joint, external, torque, force, ec)
    check(ec, "读取世界系末端力")
    values = [float(value) for value in force.content()]
    if len(values) != 3 or not all(map(math.isfinite, values)):
        raise RuntimeError(f"世界系末端力无效：{values}")
    return values[2]


def read_j6_limits(robot, sdk):
    limits = sdk.PyTypeVectorArrayDouble2()
    ec = {}
    enabled = robot.getSoftLimit(limits, ec)
    check(ec, "读取机器人软限位")
    if not enabled:
        raise RuntimeError("控制器未启用软限位，无法安全计算 J6 目标。")
    values = [list(map(float, pair)) for pair in limits.content()]
    if len(values) != 6 or any(len(pair) != 2 for pair in values):
        raise RuntimeError(f"软限位数据格式错误：{values}")
    lower, upper = values[5]
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise RuntimeError(f"J6 软限位数据无效：{lower}, {upper}")
    return lower, upper


def j6_target(robot, start, sdk):
    lower, upper = read_j6_limits(robot, sdk)
    if J6_DIRECTION not in (-1, 1):
        raise ValueError("J6_DIRECTION 必须为 +1 或 -1")
    margin = math.radians(J6_LIMIT_MARGIN_DEG)
    limit_target = upper - margin if J6_DIRECTION > 0 else lower + margin
    available_deg = math.degrees((limit_target - start) * J6_DIRECTION)
    if available_deg <= 0:
        raise RuntimeError("J6 已到旋转方向的软限位余量位置。")
    if J6_ROTATION_DEG == -1:
        return limit_target
    if J6_ROTATION_DEG <= 0:
        raise ValueError("J6_ROTATION_DEG 必须为正角度或 -1")
    degrees = min(J6_ROTATION_DEG, available_deg)
    return start + J6_DIRECTION * math.radians(degrees)


def move_and_wait(robot, sdk, command, *, target_joints=None, target_pose=None,
                  callback=None, stop_requested=None):
    call(robot.moveReset, "清空运动队列")
    command_id = sdk.PyString()
    call(robot.moveAppend, "加入运动队列", [command], command_id)
    call(robot.moveStart, "启动运动")
    deadline = time.monotonic() + MOTION_TIMEOUT_S
    start_time = time.monotonic()
    while time.monotonic() < deadline:
        if callback is not None:
            callback()
        state = call(robot.operationState, "读取运动状态")
        if stop_requested is not None and stop_requested() and state == sdk.OperationState.idle:
            return
        if target_joints is not None:
            actual = read_joints(robot)
            reached = max(abs(a - b) for a, b in zip(actual, target_joints)) < 0.02
        else:
            actual = read_pose(robot, sdk)
            reached = math.dist(actual[:3], target_pose[:3]) < 0.008
            reached = reached and max(abs(a - b) for a, b in zip(actual[3:], target_pose[3:])) < math.radians(3)
        if state == sdk.OperationState.idle and reached:
            return
        info_ec = {}
        try:
            info = robot.queryEventInfo(sdk.Event.moveExecution, info_ec)
            if info_ec.get("ec", 0) == 0 and isinstance(info, dict):
                error = info.get("error")
                if isinstance(error, dict) and error.get("ec", 0) != 0:
                    raise RuntimeError(f"控制器拒绝运动：{error}")
        except RuntimeError:
            raise
        except Exception:
            pass
        if state == sdk.OperationState.idle and time.monotonic() - start_time > 1.0:
            raise RuntimeError(f"机器人提前空闲，未到运动目标：{actual}")
        time.sleep(POLL_INTERVAL_S)
    raise TimeoutError("机器人运动等待超时。")


def move_linear(robot, sdk, target_pose, speed, *, callback=None, stop_requested=None):
    command_pose = sdk.CartesianPosition(target_pose)
    command = sdk.MoveLCommand(command_pose, int(round(speed)), 0)
    command.rotSpeed = 0.0
    move_and_wait(
        robot, sdk, command, target_pose=target_pose,
        callback=callback, stop_requested=stop_requested,
    )


def move_joints(robot, sdk, target_joints, *, callback=None, stop_requested=None):
    command = sdk.MoveAbsJCommand(
        sdk.JointPosition(target_joints), 250, 0,
    )
    command.jointSpeed = J6_SPEED_PERCENT / 100.0
    move_and_wait(
        robot, sdk, command, target_joints=target_joints,
        callback=callback, stop_requested=stop_requested,
    )


def prepare_force(robot, sdk):
    load = calibrate_force_sensor(robot, sdk)
    fc = robot.forceControl()
    call(fc.fcInit, "初始化世界系力控", sdk.FrameType.world)
    call(fc.setControlType, "设置笛卡尔阻抗模式", 1)
    cartesian_stiffness = [
        LATERAL_STIFFNESS_N_M,
        LATERAL_STIFFNESS_N_M,
        VERTICAL_STIFFNESS_N_M,
        ROTATIONAL_STIFFNESS_NM_RAD,
        ROTATIONAL_STIFFNESS_NM_RAD,
        ROTATIONAL_STIFFNESS_NM_RAD,
    ]
    print(
        "笛卡尔刚度 [X,Y,Z,Rx,Ry,Rz] = "
        f"{cartesian_stiffness}（前三项 N/m，后三项 Nm/rad）。",
        flush=True,
    )
    call(
        fc.setCartesianStiffness,
        "设置笛卡尔刚度",
        cartesian_stiffness,
    )
    call(
        fc.setCartesianControlMaxVel,
        "设置笛卡尔速度限幅",
        [0.01, 0.01, DESCENT_SPEED_MM_S / 1000.0, 0.1, 0.1, 0.1],
    )
    call(
        fc.setCartesianControlMaxWrench,
        "设置笛卡尔 Wrench 限幅",
        [MAX_WRENCH_N, MAX_WRENCH_N, MAX_WRENCH_N, 2.0, 2.0, 2.0],
    )
    call(fc.fcStart, "启动力控")
    call(fc.setLoad, "设置非实时力控负载", load)
    call(fc.setCartesianDesiredForce, "设置世界系零期望力", [0.0] * 6)
    return fc


def run_cycle(robot, sdk, a_pose, a_joints, cycle_number):
    print(f"\n===== 力控循环第 {cycle_number} 轮 =====", flush=True)
    fc = prepare_force(robot, sdk)
    force_samples = []
    for _ in range(8):
        force_samples.append(read_world_fz(robot, fc, sdk))
        time.sleep(0.05)
    baseline = sum(force_samples) / len(force_samples)
    print(f"世界系 Fz 基线={baseline:+.2f} N；基线极差={max(force_samples)-min(force_samples):.2f} N。", flush=True)

    target_down = list(a_pose)
    target_down[2] -= DESCENT_DISTANCE_MM / 1000.0
    if abs(target_down[2] - a_pose[2]) < 1e-6:
        raise RuntimeError("下压终点无效。")

    call(
        fc.setCartesianDesiredForce,
        "设置 -Z 向下期望力",
        [0.0, 0.0, -DOWNWARD_FORCE_N, 0.0, 0.0, 0.0],
    )
    print(
        f"开始 MoveL 下压：世界系 -Z 期望力={DOWNWARD_FORCE_N:.1f} N，"
        f"接触阈值={CONTACT_FORCE_N:.1f} N，行程={DESCENT_DISTANCE_MM:.1f} mm。",
        flush=True,
    )
    descent = {"contact": False, "error": None, "last_print": 0.0}
    no_contact = False

    def monitor_descent():
        delta = read_world_fz(robot, fc, sdk) - baseline
        measured = abs(delta)
        now = time.monotonic()
        if measured >= CONTACT_FORCE_N and not descent["contact"]:
            descent["contact"] = True
            print(f"检测到接触：Fz−基线={delta:+.2f} N；停止下压 MoveL。", flush=True)
            call(robot.stop, "接触后停止下压运动")
        elif now - descent["last_print"] >= 0.5:
            print(f"下压监测：Fz−基线={delta:+.2f} N，|ΔFz|={measured:.2f} N。", flush=True)
            descent["last_print"] = now

    try:
        move_linear(
            robot, sdk, target_down, DESCENT_SPEED_MM_S,
            callback=monitor_descent,
            stop_requested=lambda: descent["contact"],
        )
        if not descent["contact"]:
            no_contact = True
            print(
                f"下压走完 {DESCENT_DISTANCE_MM:.1f} mm 仍未检测到接触；"
                "跳过本轮 J6 搜索，停止力控后返回 A 点继续下一轮。",
                flush=True,
            )
        else:
            current_joints = read_joints(robot)
            target_j6 = j6_target(robot, current_joints[5], sdk)
            j6_goal = current_joints.copy()
            j6_goal[5] = target_j6
            force_state = {
                "peak": abs(read_world_fz(robot, fc, sdk) - baseline),
                "drop_count": 0,
                "low_since": None,
                "released": False,
                "last_print": 0.0,
            }
            print(
                f"开始只转 J6：目标={math.degrees(target_j6):+.1f}°，"
                f"峰值下降阈值={FORCE_DROP_DELTA_N:.1f} N，速度={J6_SPEED_PERCENT:.1f}%。",
                flush=True,
            )

            def monitor_rotation():
                delta = read_world_fz(robot, fc, sdk) - baseline
                measured = abs(delta)
                force_state["peak"] = max(force_state["peak"], measured)
                drop = force_state["peak"] - measured
                if drop >= FORCE_DROP_DELTA_N:
                    force_state["drop_count"] += 1
                else:
                    force_state["drop_count"] = 0
                now = time.monotonic()
                if force_state["drop_count"] >= 2:
                    force_state["released"] = True
                    print(f"力峰值下降确认：峰值={force_state['peak']:.2f} N，当前={measured:.2f} N。", flush=True)
                    call(robot.stop, "力下降后停止 J6")
                elif measured <= LOW_FORCE_N:
                    if force_state["low_since"] is None:
                        force_state["low_since"] = now
                    elif now - force_state["low_since"] >= LOW_FORCE_HOLD_S:
                        force_state["released"] = True
                        print("低力状态持续满足判据，停止 J6。", flush=True)
                        call(robot.stop, "低力确认后停止 J6")
                else:
                    force_state["low_since"] = None
                if now - force_state["last_print"] >= 0.5:
                    print(
                        f"J6 旋转监测：Fz−基线={delta:+.2f} N，当前力差={measured:.2f} N，"
                        f"峰值={force_state['peak']:.2f} N，峰值差={drop:.2f} N。",
                        flush=True,
                    )
                    force_state["last_print"] = now

            move_joints(
                robot, sdk, j6_goal,
                callback=monitor_rotation,
                stop_requested=lambda: force_state["released"],
            )
            if not force_state["released"]:
                raise RuntimeError("J6 到达配置角度但未检测到力下降；保持在当前位并停止。")
    finally:
        try:
            call(fc.setCartesianDesiredForce, "撤销期望力", [0.0] * 6)
        except Exception:
            pass
        try:
            call(fc.fcStop, "停止力控")
        except Exception:
            pass

    # Return to the cycle A joints after force control has stopped.
    move_joints(robot, sdk, a_joints)
    if no_contact:
        print("本轮无接触，已返回 A 点，循环继续。", flush=True)
    else:
        print("本轮完成，已返回 A 点。", flush=True)


def main():
    parser = argparse.ArgumentParser(description="单文件 SR3 力控下压与 J6 搜槽循环")
    parser.add_argument("--once", action="store_true", help="仅运行一轮")
    args = parser.parse_args()

    if not SDK_DIR.is_dir():
        raise FileNotFoundError(f"xCore SDK 目录不存在：{SDK_DIR}")
    sdk_handle = os.add_dll_directory(str(SDK_DIR)) if hasattr(os, "add_dll_directory") else None
    if str(SDK_DIR) not in sys.path:
        sys.path.insert(0, str(SDK_DIR))
    import xCoreSDK_python as sdk  # type: ignore
    _ = sdk_handle  # Keep Windows DLL search handle alive.

    robot = sdk.xMateRobot(ROBOT_IP, LOCAL_IP)
    connected = False
    try:
        call(robot.connectToRobot, "连接 SR3")
        connected = True
        call(robot.setDefaultConfOpt, "关闭 confData 逆解约束", False)
        call(robot.setOperateMode, "切换自动模式", sdk.OperateMode.automatic)
        call(robot.setMotionControlMode, "设置非实时运动模式", sdk.MotionControlMode.NrtCommandMode)
        call(robot.setPowerState, "机器人上电", True)
        call(robot.adjustSpeedOnline, "设置在线速度倍率", 1.0)
        call(robot.adjustAcceleration, "设置运动加速度", 1.0, 1.0)

        a_pose = read_pose(robot, sdk)
        a_joints = read_joints(robot)
        print("当前位姿作为循环 A 点：", [round(value, 4) for value in a_pose], flush=True)
        print("力控参数：", f"Fz期望=-{DOWNWARD_FORCE_N:.1f} N，接触阈值={CONTACT_FORCE_N:.1f} N，", flush=True)
        print("J6 搜索：", f"速度={J6_SPEED_PERCENT:.1f}%，角度={J6_ROTATION_DEG}°（-1=软限位前留余量）。", flush=True)
        target = list(a_pose)
        target[2] -= DESCENT_DISTANCE_MM / 1000.0
        call(
            robot.checkPath,
            "只读预检 A-B 下压路径",
            sdk.CartesianPosition(a_pose),
            a_joints,
            sdk.CartesianPosition(target),
        )
        input("确认 A-B 下压路径和 J6 旋转空间已清空后，按回车开始循环；Ctrl+C 停止：")

        cycle = 0
        while not args.once or cycle == 0:
            cycle += 1
            run_cycle(robot, sdk, a_pose, a_joints, cycle)
    except KeyboardInterrupt:
        print("收到 Ctrl+C，停止循环。", flush=True)
    finally:
        if connected:
            try:
                robot.stop({})
            except Exception:
                pass
            try:
                robot.setOperateMode(sdk.OperateMode.manual, {})
            except Exception:
                pass
            try:
                robot.disconnectFromRobot({})
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
