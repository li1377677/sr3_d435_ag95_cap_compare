# -*- coding: utf-8 -*-
"""Standalone one-shot test of the middle-on-lower force-guided assembly motion."""
from __future__ import annotations

import argparse
import time

import numpy as np

import config
from force_io import read_cartesian_force
from sr3_robot import SR3Robot


def run_force_test_cycles(robot, start_joints, *, max_cycles=None, insertion=None):
    """Run the assembly force-guided insert repeatedly, returning to the taught A joints."""
    if insertion is None:
        from assembly import force_guided_middle_insert
        insertion = lambda robot, plan: force_guided_middle_insert(
            robot,
            plan,
            downward_force_n=config.ASSEMBLY_DOWNWARD_FORCE_N,
            search_distance_mm=config.ASSEMBLY_FORCE_CYCLE_SEARCH_DISTANCE_MM,
        )
    cycle = 0
    while max_cycles is None or cycle < max_cycles:
        cycle += 1
        started = time.monotonic()
        plan = {}
        print(f"\n===== 力控对槽测试第 {cycle} 轮 =====", flush=True)
        insertion(robot, plan)
        from assembly import _assert_robot_ready
        _assert_robot_ready(robot, "返回测试 A 点")
        robot.status_text = f"第 {cycle} 轮完成，返回 A 点"
        robot.move_joints(start_joints)
        print(
            f"第 {cycle} 轮完成并回到 A：模式={plan.get('insert_mode', 'force_drop_during_continuous_j6')}，"
            f"下压={plan.get('insert_depth_mm', float('nan')):.1f} mm，"
            f"J6 转角={plan.get('insert_j6_rotation_deg', float('nan')):+.1f}°，"
            f"用时={time.monotonic()-started:.2f} s。",
            flush=True,
        )


def main(*, max_cycles=None):
    robot = SR3Robot()
    try:
        robot.connect()
        robot.validate_base_frame()
        config.OPERATE_MODE = "automatic"
        robot.prepare_motion()

        a_pose = robot.get_pose_rpy().copy()
        start_joints = robot.get_joints()
        travel_m = config.ASSEMBLY_FORCE_CYCLE_SEARCH_DISTANCE_MM / 1000.0
        end_pose = robot.offset_pose_world_z(a_pose, -travel_m)
        print("单次装配力控流程测试：不使用相机、视觉或夹爪。")
        print("启动当前位姿作为 A 点：", np.round(a_pose, 4).tolist())
        print("请先在 Robot Assist 中将工具调成竖直向下；本程序不会改姿态。")
        print(
            f"下压接触阈值={config.ASSEMBLY_CONTACT_FORCE_N:.1f} N，"
            f"测试 A 点最大下行搜索距离={config.ASSEMBLY_FORCE_CYCLE_SEARCH_DISTANCE_MM:.1f} mm，"
            f"速度={config.ASSEMBLY_INSERT_SPEED_MM_S:.1f} mm/s。"
        )
        print(
            f"连续 J6 速度={config.ASSEMBLY_J6_SPEED_PERCENT:.1f}%，"
            f"J6 搜索角度={config.ASSEMBLY_J6_ROTATION_DEG:.1f}°（-1=转到方向限位），"
            f"下压及旋转期间世界系 -Z 向下期望力="
            f"{config.ASSEMBLY_DOWNWARD_FORCE_N:.1f} N，"
            f"新增反力触发阈值={config.ASSEMBLY_CONTACT_FORCE_N:.1f} N；"
            "不设置软件最大力停机门槛。"
        )
        print("先只读预检最大下压行程……")
        robot.check_linear_path(a_pose, start_joints, end_pose)
        input("清空工具下方和 J6 旋转空间后按回车开始循环；终端 Ctrl+C 手动停止：")

        from assembly import validate_assembly_config
        validate_assembly_config()
        run_force_test_cycles(robot, start_joints, max_cycles=max_cycles)
    except KeyboardInterrupt:
        print("已请求停止力控往返循环。")
    finally:
        if robot.robot is not None:
            try:
                robot.robot.stop({})
            except Exception:
                pass
        robot.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--once",
        action="store_true",
        help="只运行一轮并回到 A 点，便于验证接触后持续下压力。",
    )
    args = parser.parse_args()
    main(max_cycles=1 if args.once else None)
