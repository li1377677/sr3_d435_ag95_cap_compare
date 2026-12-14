# -*- coding: utf-8 -*-
"""Standalone SR3 Cartesian force/stiffness test; never runs assembly motion.

Default mode only connects and logs six-axis wrench. To apply a bounded test
force, pass --apply-force and confirm interactively. No MoveL/MoveJ is issued
while force control is active.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import config
from force_io import calibrate_force_sensor_with_toolset_load, set_force_control_load
from sr3_robot import SR3Robot, _check


# Conservative stepped test for an isolated, unobstructed verification only.
TEST_FORCE_LEVELS_N = (0.0, -3.0, -8.0, 0.0)
TEST_MAX_WRENCH = [10.0, 10.0, 10.0, 2.0, 2.0, 2.0]
TEST_MAX_CART_VEL = [0.003, 0.003, 0.003, 0.05, 0.05, 0.05]
TEST_CARTESIAN_STIFFNESS = [500.0, 500.0, 0.0, 100.0, 100.0, 100.0]
TEST_MAX_DISPLACEMENT_M = 0.010
TEST_MAX_FORCE_DELTA_N = 10.0
TEST_PHASE_DURATION_S = 2.0
SAMPLE_PERIOD_S = 0.05


class TestLimitReached(Exception):
    """Expected bounded-test stop, reported without a Python traceback."""


def read_wrench(robot: SR3Robot, fc) -> tuple[np.ndarray, np.ndarray]:
    sdk = robot.sdk
    joint = sdk.PyTypeVectorDouble()
    external = sdk.PyTypeVectorDouble()
    torque = sdk.PyTypeVectorDouble()
    force = sdk.PyTypeVectorDouble()
    ec = {}
    fc.getEndTorque(sdk.FrameType.world, joint, external, torque, force, ec)
    _check(ec, "读取世界系六维末端力/力矩")
    force_values = np.asarray(list(force.content()), dtype=float)
    torque_values = np.asarray(list(torque.content()), dtype=float)
    if force_values.shape != (3,) or torque_values.shape != (3,):
        raise RuntimeError(
            f"六维末端反馈长度异常：F={force_values.tolist()}, T={torque_values.tolist()}"
        )
    if not np.isfinite(force_values).all() or not np.isfinite(torque_values).all():
        raise RuntimeError("六维末端力/力矩包含 NaN 或 Inf。")
    return force_values, torque_values


def confirm_test() -> None:
    print("\n即将启动独立的分段笛卡尔期望力测试：世界 Z 方向 0 → -3 → -8 → 0 N。")
    print("配置：Z 刚度=0，XY 刚度=500 N/m，最大位移 10 mm，软件力差边界 10 N。")
    print("测试不会执行 MoveL/MoveJ；工具应在固定软垫上方约 1-2 mm，可能压缩软垫。")
    print("请勿用手承受测试力；手和身体离开机械臂/夹爪运动路径。")
    print("请先在 Robot Assist 确认控制器碰撞检测已启用，急停可立即触及。")
    answer = input("确认软垫固定、碰撞检测开启且人员离开运动路径后，输入 APPLY STEP TEST：").strip()
    if answer != "APPLY STEP TEST":
        raise RuntimeError("未确认测试条件，已取消力控测试。")


def run_force_trial(robot: SR3Robot) -> None:
    confirm_test()
    # This test must not inherit the project's normal setting that disables the
    # controller collision detector. False means leave the controller setting
    # untouched; the operator must verify that it is enabled in Robot Assist.
    config.DISABLE_CONTROLLER_COLLISION_DETECTION = False
    config.OPERATE_MODE = "automatic"
    robot.prepare_motion()

    sdk = robot.sdk
    fc = robot.robot.forceControl()
    start_pose = robot.get_pose_rpy()
    start_position = start_pose[:3].copy()
    active = False
    try:
        tool_load = calibrate_force_sensor_with_toolset_load(robot)
        ec = {}
        fc.fcInit(sdk.FrameType.world, ec)
        _check(ec, "初始化世界系力控")
        ec = {}
        fc.setControlType(1, ec)
        _check(ec, "选择笛卡尔阻抗控制")
        ec = {}
        fc.setCartesianStiffness(TEST_CARTESIAN_STIFFNESS, ec)
        _check(ec, "设置笛卡尔刚度")
        ec = {}
        fc.setCartesianControlMaxVel(TEST_MAX_CART_VEL, ec)
        _check(ec, "设置笛卡尔速度限幅")
        ec = {}
        fc.setCartesianControlMaxWrench(TEST_MAX_WRENCH, ec)
        _check(ec, "设置笛卡尔 Wrench 限幅")

        ec = {}
        fc.fcStart(ec)
        _check(ec, "启动力控")
        active = True
        set_force_control_load(fc, tool_load)
        started = time.monotonic()
        ec = {}
        fc.setCartesianDesiredForce([0.0] * 6, ec)
        _check(ec, "设置零期望力以采集力控基线")
        baseline_force_samples = []
        baseline_torque_samples = []
        for _ in range(20):
            force, torque = read_wrench(robot, fc)
            baseline_force_samples.append(force)
            baseline_torque_samples.append(torque)
            time.sleep(SAMPLE_PERIOD_S)
        baseline_force = np.mean(baseline_force_samples, axis=0)
        baseline_torque = np.mean(baseline_torque_samples, axis=0)
        print(
            "力控启动后的 0 N 基线："
            f"Fxyz={np.round(baseline_force, 3).tolist()} N，"
            f"Txyz={np.round(baseline_torque, 3).tolist()} Nm；"
            f"Fz 标准差={np.std(np.asarray(baseline_force_samples)[:, 2]):.3f} N。",
            flush=True,
        )

        for target_fz in TEST_FORCE_LEVELS_N:
            ec = {}
            fc.setCartesianDesiredForce([0.0, 0.0, target_fz, 0.0, 0.0, 0.0], ec)
            _check(ec, f"设置世界系 Fz={target_fz:+.1f} N")
            print(f"阶段开始：世界系期望 Fz={target_fz:+.1f} N，持续 {TEST_PHASE_DURATION_S:.1f}s。", flush=True)
            phase_started = time.monotonic()
            force_samples = []
            torque_samples = []
            max_displacement = 0.0
            while time.monotonic() - phase_started < TEST_PHASE_DURATION_S:
                pose = robot.get_pose_rpy()
                displacement = float(np.linalg.norm(pose[:3] - start_position))
                force, torque = read_wrench(robot, fc)
                delta_force = force - baseline_force
                delta_torque = torque - baseline_torque
                force_samples.append(delta_force)
                torque_samples.append(delta_torque)
                max_displacement = max(max_displacement, displacement)
                if displacement >= TEST_MAX_DISPLACEMENT_M:
                    delta_position_mm = (pose[:3] - start_position) * 1000.0
                    print(
                        f"位移边界触发：当前阶段 Fz={target_fz:+.1f} N，"
                        f"相对起点 XYZ={np.round(delta_position_mm, 2).tolist()} mm，"
                        f"ΔFxyz={np.round(delta_force, 2).tolist()} N，"
                        f"|ΔF|={np.linalg.norm(delta_force):.2f} N；先停止机器人。",
                        flush=True,
                    )
                    try:
                        ec = {}
                        robot.robot.stop(ec)
                        _check(ec, "位移边界触发后停止机器人")
                    except Exception as stop_exc:
                        print(f"机器人 stop 请求失败：{stop_exc}", flush=True)
                    raise TestLimitReached(
                        f"达到软件位移边界 {TEST_MAX_DISPLACEMENT_M*1000:.1f} mm；停止分段测试。"
                    )
                if float(np.linalg.norm(delta_force)) >= TEST_MAX_FORCE_DELTA_N:
                    print(
                        f"力差边界触发：当前阶段 Fz={target_fz:+.1f} N，"
                        f"ΔFxyz={np.round(delta_force, 2).tolist()} N，"
                        f"|ΔF|={np.linalg.norm(delta_force):.2f} N，"
                        f"位移={displacement*1000:.2f} mm；先停止机器人。",
                        flush=True,
                    )
                    try:
                        ec = {}
                        robot.robot.stop(ec)
                        _check(ec, "力差边界触发后停止机器人")
                    except Exception as stop_exc:
                        print(f"机器人 stop 请求失败：{stop_exc}", flush=True)
                    raise TestLimitReached(
                        f"达到软件力差边界 {TEST_MAX_FORCE_DELTA_N:.1f} N；停止分段测试。"
                    )
                time.sleep(SAMPLE_PERIOD_S)
            force_array = np.asarray(force_samples)
            torque_array = np.asarray(torque_samples)
            print(
                f"阶段结果 Fz={target_fz:+.1f} N："
                f"平均 ΔFxyz={np.round(force_array.mean(axis=0), 3).tolist()} N，"
                f"Fxyz 标准差={np.round(force_array.std(axis=0), 3).tolist()} N，"
                f"平均 ΔTxyz={np.round(torque_array.mean(axis=0), 3).tolist()} Nm，"
                f"阶段最大位移={max_displacement*1000:.2f} mm。",
                flush=True,
            )
    finally:
        if active:
            # First remove the command, then stop force control. Do not issue a
            # position move as part of cleanup.
            try:
                ec = {}
                fc.setCartesianDesiredForce([0.0] * 6, ec)
                _check(ec, "清除期望 Wrench")
            finally:
                ec = {}
                fc.fcStop(ec)
                _check(ec, "停止力控")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply-force", action="store_true",
        help="明确启用 1 N 世界系 +Z 测试；不带此参数时只读记录力/力矩。",
    )
    args = parser.parse_args()
    robot = SR3Robot()
    try:
        robot.connect()
        robot.validate_base_frame()
        fc = robot.robot.forceControl()
        if args.apply_force:
            run_force_trial(robot)
        else:
            print("只读模式：记录 10 秒世界系六维力/力矩，不改变控制模式或下发运动。")
            for _ in range(200):
                force, torque = read_wrench(robot, fc)
                print(
                    f"t={time.monotonic():.3f} Fxyz={np.round(force, 3).tolist()} N "
                    f"Txyz={np.round(torque, 3).tolist()} Nm",
                    flush=True,
                )
                time.sleep(SAMPLE_PERIOD_S)
    except KeyboardInterrupt:
        print("收到 Ctrl+C，结束测试。")
    except TestLimitReached as exc:
        print(f"测试按设定边界正常停止：{exc}")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
