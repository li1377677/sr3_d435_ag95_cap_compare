# -*- coding: utf-8 -*-
"""Assemble nested parts in order: middle onto lower, then upper onto middle."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import msvcrt
import time

import cv2
import numpy as np
import pyrealsense2 as rs

import config
from ag95_gripper import AG95Gripper
from cap_vision import (detect_caps, draw_caps, load_cap_detector,
                        refine_white_part_center_rgb, refine_white_part_head_center_rgb)
from d435_camera import D435Camera
from force_io import (
    calibrate_force_sensor_with_toolset_load,
    read_cartesian_force,
    read_current_toolset_load,
    set_force_control_load,
)
from geometry import (camera_point_to_base, correct_target_point_camera,
                      median_depth_point, configured_grasp_rpy,
                      flange_pose_for_grasp, load_cam2flange, pose_rpy_to_matrix,
                      sr3_rpy_to_rotation, transform_point)
from grasp_cycle import grasp_target_base, plan_cycle, tool_center
from sr3_robot import SR3Robot, _check
from text_render import configure_display_window, draw_texts

WINDOW = "SR3 Cap Assembly"


class AssemblyHoldError(RuntimeError):
    """Assembly failed or remains unverified; retain grip and end this run."""


def run_middle_insert_for_assembly(robot, plan, checkpoint, gripper=None):
    """Allow only a force-release result to advance the middle-on-lower assembly."""
    plan["insertion_verified"] = False
    plan["insertion_result"] = "pending"
    plan["insertion_state"] = "CONTACT_DETECT"
    try:
        if gripper is None:
            force_guided_middle_insert(
                robot,
                plan,
                checkpoint,
                downward_force_n=config.ASSEMBLY_DOWNWARD_FORCE_N,
                calibrate_sensor=not plan.get("force_sensor_calibrated", False),
            )
        else:
            force_guided_middle_insert(
                robot,
                plan,
                checkpoint,
                gripper=gripper,
                downward_force_n=config.ASSEMBLY_DOWNWARD_FORCE_N,
                calibrate_sensor=not plan.get("force_sensor_calibrated", False),
            )
    except BaseException as exc:
        plan["insertion_result"] = "failed"
        plan["insertion_state"] = "SAFE_HOLD"
        plan["insertion_error"] = f"{type(exc).__name__}: {exc}"
        try:
            ec = {}
            robot.robot.stop(ec)
            _check(ec, "中下装配失败后停止运动")
        except Exception as stop_exc:
            plan["hold_stop_error"] = str(stop_exc)
        raise

    plan["insertion_state"] = "VERIFY_SUCCESS"
    mode = plan.get("insert_mode", "unknown")
    if mode == "force_drop_during_continuous_j6":
        plan["insertion_verified"] = True
        plan["insertion_result"] = "force_release_confirmed"
        plan["insertion_state"] = "SUCCESS"
        print(
            "J6 对槽期间力释放判据通过（相邻力差突降达到配置阈值，"
            "或力差进入持续低力区）；"
            f"下压深度={plan.get('insert_depth_mm', float('nan')):.1f} mm，"
            f"J6 转角={plan.get('insert_j6_rotation_deg', float('nan')):+.1f}°。"
            "按中下装配成功处理，继续松爪并装配上件。",
            flush=True,
        )
        return

    plan["insertion_result"] = "unverified"
    if mode == "no_contact_depth_reached":
        reason = "已走完无接触搜索行程；这不能证明中件已进入下件"
    else:
        reason = f"对槽函数返回未验证的结果 {mode!r}"
    plan["insertion_hold_reason"] = reason
    plan["insertion_state"] = "SAFE_HOLD"
    robot.status_text = "中下装配未验证，保持夹持"
    ec = {}
    robot.robot.stop(ec)
    _check(ec, "中下装配待确认时停止运动")
    raise AssemblyHoldError(
        f"{reason}。本阶段尚未实现深度/六维力联合成功判定；"
        "保持夹持，不自动松爪或进入上件装配。"
    )


def validate_assembly_config():
    clearance = float(config.ASSEMBLY_RELEASE_CLEARANCE_M)
    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError("ASSEMBLY_RELEASE_CLEARANCE_M 必须是大于或等于 0 的有限数值（米）。")
    classes = (config.ASSEMBLY_BASE_CLASS, config.ASSEMBLY_MID_CLASS, config.ASSEMBLY_TOP_CLASS)
    if len({str(name).casefold() for name in classes}) != 3:
        raise ValueError("下、中、上三个装配类别必须互不相同。")
    numeric = {
        "ASSEMBLY_NO_CONTACT_INSERT_DISTANCE_MM": config.ASSEMBLY_NO_CONTACT_INSERT_DISTANCE_MM,
        "ASSEMBLY_CONTACT_FORCE_N": config.ASSEMBLY_CONTACT_FORCE_N,
        "ASSEMBLY_RELEASE_FORCE_N": config.ASSEMBLY_RELEASE_FORCE_N,
        "ASSEMBLY_RELEASE_HOLD_S": config.ASSEMBLY_RELEASE_HOLD_S,
        "ASSEMBLY_FORCE_DROP_DELTA_N": config.ASSEMBLY_FORCE_DROP_DELTA_N,
        "ASSEMBLY_FORCE_BASELINE_WARN_RANGE_N": config.ASSEMBLY_FORCE_BASELINE_WARN_RANGE_N,
        "ASSEMBLY_INSERT_SPEED_MM_S": config.ASSEMBLY_INSERT_SPEED_MM_S,
        "ASSEMBLY_J6_SPEED_PERCENT": config.ASSEMBLY_J6_SPEED_PERCENT,
        "ASSEMBLY_J6_ROTATION_DEG": config.ASSEMBLY_J6_ROTATION_DEG,
        "ASSEMBLY_J6_LIMIT_MARGIN_DEG": config.ASSEMBLY_J6_LIMIT_MARGIN_DEG,
        "ASSEMBLY_DOWNWARD_FORCE_N": config.ASSEMBLY_DOWNWARD_FORCE_N,
        "ASSEMBLY_MAX_WRENCH_N": config.ASSEMBLY_MAX_WRENCH_N,
        "ASSEMBLY_PRE_ROTATION_GRIPPER_OPEN_PERCENT": config.ASSEMBLY_PRE_ROTATION_GRIPPER_OPEN_PERCENT,
        "ASSEMBLY_RGB_FINE_VIEW_LIFT_MM": config.ASSEMBLY_RGB_FINE_VIEW_LIFT_MM,
        "ASSEMBLY_RGB_FINE_X_COMPENSATION_MM": config.ASSEMBLY_RGB_FINE_X_COMPENSATION_MM,
        "ASSEMBLY_RGB_FINE_Y_COMPENSATION_MM": config.ASSEMBLY_RGB_FINE_Y_COMPENSATION_MM,
        "ASSEMBLY_RGB_FINE_CROSS_CLASS_CONFIDENCE": config.ASSEMBLY_RGB_FINE_CROSS_CLASS_CONFIDENCE,
        "ASSEMBLY_RGB_FINE_SEARCH_RADIUS_PX": config.ASSEMBLY_RGB_FINE_SEARCH_RADIUS_PX,
    }
    if not all(np.isfinite(float(value)) for value in numeric.values()):
        raise ValueError("装配力控/旋转参数必须是有限数值。")
    if not 0 < config.ASSEMBLY_INSERT_SPEED_MM_S <= 20:
        raise ValueError("力控找接触的下压速度必须在 (0, 20] mm/s。")
    if config.ASSEMBLY_NO_CONTACT_INSERT_DISTANCE_MM <= 0:
        raise ValueError("从视觉放置点继续下行的最大搜索距离必须大于 0 mm。")
    if config.ASSEMBLY_CONTACT_FORCE_N <= 0 or not 0 <= config.ASSEMBLY_RELEASE_FORCE_N < config.ASSEMBLY_CONTACT_FORCE_N:
        raise ValueError("接触力必须大于 0，撤力阈值必须在 [0, 接触力) 范围内。")
    if config.ASSEMBLY_FORCE_DROP_DELTA_N <= 0:
        raise ValueError("力突降阈值必须大于 0。")
    if config.ASSEMBLY_RELEASE_HOLD_S <= 0 or not 0 < config.ASSEMBLY_J6_SPEED_PERCENT <= 100:
        raise ValueError("撤力稳定时间和 J6 速度设置无效。")
    if config.ASSEMBLY_J6_ROTATION_DEG != -1 and config.ASSEMBLY_J6_ROTATION_DEG <= 0:
        raise ValueError("J6 搜索角度必须为正数，或设置为 -1 转到 J6 限位。")
    if config.ASSEMBLY_J6_LIMIT_MARGIN_DEG < 0 or config.ASSEMBLY_J6_LIMIT_MARGIN_DEG >= 30:
        raise ValueError("J6 软限位预留角度必须在 [0, 30) 度范围内。")
    if config.ASSEMBLY_DOWNWARD_FORCE_N < 0 or config.ASSEMBLY_MAX_WRENCH_N <= 0:
        raise ValueError("中下装配下压力必须非负，Wrench 限幅必须为正数。")
    if not 0 <= config.ASSEMBLY_PRE_ROTATION_GRIPPER_OPEN_PERCENT <= 100:
        raise ValueError("J6 旋转前夹爪松开行程百分比必须在 [0, 100] 范围内。")
    if config.ASSEMBLY_FORCE_BASELINE_SAMPLES < 1 or config.ASSEMBLY_FORCE_BASELINE_INTERVAL_S < 0:
        raise ValueError("力反馈基线采样次数必须为正，采样间隔不能为负。")
    if config.ASSEMBLY_FORCE_BASELINE_WARN_RANGE_N < 0:
        raise ValueError("力基线波动告警阈值不能为负。")
    if config.ASSEMBLY_RGB_FINE_VIEW_LIFT_MM < 0:
        raise ValueError("RGB-D 精定位观察位抬升距离不能为负。")
    if not (
        0 < config.ASSEMBLY_RGB_FINE_CROSS_CLASS_CONFIDENCE
        < config.ASSEMBLY_RGB_FINE_FALLBACK_CONFIDENCE
        < config.ASSEMBLY_RGB_FINE_DETECTION_CONFIDENCE <= 1
    ):
        raise ValueError("RGB-D 精定位兜底置信度须满足 0 < 跨类别兜底 < 同类别兜底 < 常规值 <= 1。")
    if config.ASSEMBLY_RGB_FINE_SEARCH_RADIUS_PX < 20:
        raise ValueError("RGB 精定位搜索半径至少为 20 像素。")
    if config.ASSEMBLY_RGB_FINE_LOCALIZATION not in (0, 1):
        raise ValueError("ASSEMBLY_RGB_FINE_LOCALIZATION 只能设置为 1（启用）或 0（关闭）。")
    if config.ASSEMBLY_ROTATION_DIRECTION not in (-1, 1):
        raise ValueError("ASSEMBLY_ROTATION_DIRECTION 只能是 1 或 -1。")
    return clearance


def validate_assembly_classes(model_names):
    if isinstance(model_names, dict):
        available = {str(name).casefold() for name in model_names.values()}
    else:
        available = {str(name).casefold() for name in model_names}
    configured = (config.ASSEMBLY_BASE_CLASS, config.ASSEMBLY_MID_CLASS, config.ASSEMBLY_TOP_CLASS)
    missing = [name for name in configured if str(name).casefold() not in available]
    if missing:
        raise ValueError(
            f"装配类别 {missing} 不在当前检测模型类别中；模型类别：{sorted(available)}。"
        )


def _read_world_force_z(robot, fc):
    return float(read_cartesian_force(robot, fc)[2])


def _initialize_assembly_force(robot, fc, *, max_cartesian_wrench_n=None):
    sdk = robot.sdk
    # Force-sensor calibration is performed once before grasp (formal assembly)
    # or once at the test A point (force_cycle). Do not recalibrate here.
    ec = {}
    fc.fcInit(sdk.FrameType.world, ec)
    _check(ec, "初始化装配世界系力控")
    ec = {}
    fc.setControlType(1, ec)
    _check(ec, "设置装配笛卡尔阻抗")
    ec = {}
    fc.setCartesianStiffness([
        config.ASSEMBLY_LATERAL_STIFFNESS_N_M,
        config.ASSEMBLY_LATERAL_STIFFNESS_N_M,
        config.ASSEMBLY_VERTICAL_STIFFNESS_N_M,
        config.ASSEMBLY_ROTATIONAL_STIFFNESS_NM_RAD,
        config.ASSEMBLY_ROTATIONAL_STIFFNESS_NM_RAD,
        config.ASSEMBLY_ROTATIONAL_STIFFNESS_NM_RAD,
    ], ec)
    _check(ec, "设置装配笛卡尔刚度")
    ec = {}
    fc.setCartesianControlMaxVel([
        0.01, 0.01, config.ASSEMBLY_INSERT_SPEED_MM_S / 1000.0,
        0.1, 0.1, 0.1,
    ], ec)
    _check(ec, "设置装配力控速度上限")
    if max_cartesian_wrench_n is not None:
        wrench_limit = float(max_cartesian_wrench_n)
        if not np.isfinite(wrench_limit) or wrench_limit <= 0:
            raise ValueError("笛卡尔 Wrench 限幅必须是正有限数值。")
        ec = {}
        fc.setCartesianControlMaxWrench(
            [wrench_limit, wrench_limit, wrench_limit, 2.0, 2.0, 2.0], ec,
        )
        _check(ec, "设置测试阶段笛卡尔 Wrench 限幅")
    ec = {}
    fc.fcStart(ec)
    _check(ec, "启动装配力控")
    try:
        _, tool_load = read_current_toolset_load(robot)
        set_force_control_load(fc, tool_load)
    except Exception:
        try:
            fc.fcStop({})
        except Exception:
            pass
        raise
    ec = {}
    fc.setCartesianDesiredForce([0.0] * 6, ec)
    _check(ec, "设置装配零期望力")


def _assert_robot_ready(robot, stage):
    sdk = robot.sdk
    robot_obj = robot.robot
    ec = {}
    power = robot_obj.powerState(ec)
    _check(ec, f"{stage}前读取机器人电源状态")
    ec = {}
    mode = robot_obj.operateMode(ec)
    _check(ec, f"{stage}前读取机器人操作模式")
    ec = {}
    operation = robot_obj.operationState(ec)
    _check(ec, f"{stage}前读取机器人运行状态")
    if power != sdk.PowerState.on or mode != sdk.OperateMode.automatic or operation != sdk.OperationState.idle:
        raise RuntimeError(
            f"{stage}前机器人状态不允许启动运动：power={power}, mode={mode}, operation={operation}。"
            f"控制器最新错误日志：{robot._latest_controller_errors()}。"
            "若 power=off/estop/gstop，先检查控制器保护状态并人工恢复；程序不会自动上电。"
        )


def update_force_release_detector(state, measured_force_delta, now):
    """Detect release only after rotation has first established real contact load."""
    measured = float(measured_force_delta)
    peak = max(float(state.get("peak_force", state.get("last_force", measured))), measured)
    force_drop = peak - measured
    state["peak_force"] = peak
    state["last_force"] = measured
    armed_before = bool(state.get("release_armed", False))
    release_armed = armed_before or peak >= config.ASSEMBLY_CONTACT_FORCE_N
    state["release_armed"] = release_armed
    if not release_armed:
        # A low force at J6 start is not evidence of slot entry: there may have
        # been no sustained contact load to release in the first place.
        state["drop_confirm_count"] = 0
        state["low_since"] = None
        return False, False, peak
    if force_drop >= config.ASSEMBLY_FORCE_DROP_DELTA_N:
        state["drop_confirm_count"] = state.get("drop_confirm_count", 0) + 1
    else:
        state["drop_confirm_count"] = 0
    sudden_drop = state["drop_confirm_count"] >= 2
    if sudden_drop:
        state["low_since"] = now
        return True, True, peak
    if measured <= config.ASSEMBLY_RELEASE_FORCE_N:
        if state["low_since"] is None:
            state["low_since"] = now
        released = now - state["low_since"] >= config.ASSEMBLY_RELEASE_HOLD_S
    else:
        state["low_since"] = None
        released = False
    return released, sudden_drop, peak


def calculate_j6_rotation_target(
    start_j6, rotation_direction, configured_degrees, joint_limits,
    margin_degrees=0.0,
):
    """Return a relative J6 target bounded by the controller's live soft limits."""
    direction = int(rotation_direction)
    start = float(start_j6)
    requested = float(configured_degrees)
    limits = np.asarray(joint_limits, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
        raise RuntimeError(f"SR3 返回的 J6 软限位无效：{limits.tolist()}。")
    if direction not in (-1, 1):
        raise ValueError(f"J6 旋转方向必须是 -1 或 +1：{direction}")
    margin = np.deg2rad(float(margin_degrees))
    joint_limit = limits[1] - margin if direction > 0 else limits[0] + margin
    available = joint_limit - start
    if direction * available <= 0:
        raise RuntimeError(
            f"J6 当前角度={np.degrees(start):+.1f}°，已到配置方向的软限位余量位置。"
        )
    if requested == -1:
        return joint_limit, f"J6 软限位余量位置 {np.degrees(joint_limit):+.1f}°"

    requested_rotation = np.deg2rad(requested * direction)
    if direction * requested_rotation > direction * available:
        return joint_limit, (
            f"可达 J6 软限位余量位置 {np.degrees(joint_limit):+.1f}° "
            f"（请求 {requested:.1f}° 超出余量）"
        )
    return start + requested_rotation, f"指定转角 {requested:.1f}°"


def read_j6_soft_limits(robot):
    """Read and validate the controller's live soft limits for J6."""
    vector_type = getattr(robot.sdk, "PyTypeVectorArrayDouble2", None)
    if vector_type is None:
        raise RuntimeError("当前 xCoreSDK 缺少 PyTypeVectorArrayDouble2，无法安全读取 J6 软限位。")
    limits = vector_type()
    ec = {}
    enabled = robot.robot.getSoftLimit(limits, ec)
    _check(ec, "读取 SR3 软限位")
    if not enabled:
        raise RuntimeError("SR3 当前未启用软限位，无法确定 J6 可用角度；停止下发旋转。")
    try:
        values = np.asarray(limits.content(), dtype=float)
    except Exception as exc:
        raise RuntimeError(f"无法解析 SR3 软限位输出：{exc}") from exc
    if values.shape != (6, 2) or not np.isfinite(values).all():
        raise RuntimeError(f"SR3 软限位数据格式异常，期望 6×2 弧度数组，实际为 {values.shape}。")
    if np.any(values[:, 0] >= values[:, 1]):
        raise RuntimeError(f"SR3 返回了上下限颠倒或相等的软限位：{values.tolist()}。")
    return values[5]


def calculate_gripper_relax_target(position_per_mille, opening_percent):
    """Move the AG95 target a percentage of its calibrated stroke toward open."""
    position = int(position_per_mille)
    if not 0 <= position <= 1000:
        raise ValueError(f"AG95 位置反馈超出 0-1000：{position}")
    opening = float(opening_percent)
    if not np.isfinite(opening) or not 0 <= opening <= 100:
        raise ValueError("夹爪张开行程百分比必须在 [0, 100] 范围内。")
    return min(1000, position + int(round(opening * 10.0)))


def validate_no_contact_depth(distance_mm):
    required_depth_mm = float(config.ASSEMBLY_NO_CONTACT_INSERT_DISTANCE_MM)
    if float(distance_mm) < required_depth_mm - 1.0:
        raise RuntimeError(
            f"没有检测到接触，但实际越过视觉放置点仅 {float(distance_mm):.1f} mm，"
            f"未达到无接触判定深度 {required_depth_mm:.1f} mm；保持夹持并停止。"
        )


def force_guided_middle_insert(
    robot,
    plan,
    checkpoint=lambda: None,
    *,
    gripper=None,
    downward_force_n=0.0,
    search_distance_mm=None,
    calibrate_sensor=True,
):
    """Step downward until contact, then rotate only J6 until the contact force releases."""
    sdk = robot.sdk
    fc = robot.robot.forceControl()
    active = False
    contact = False
    downward_force_n = float(downward_force_n)
    if not np.isfinite(downward_force_n) or downward_force_n < 0:
        raise ValueError("向下期望力必须是大于或等于 0 的有限牛顿值。")
    try:
        if calibrate_sensor:
            _assert_robot_ready(robot, "力传感器标定")
            calibrate_force_sensor_with_toolset_load(robot)
        _initialize_assembly_force(
            robot,
            fc,
            max_cartesian_wrench_n=(
                config.ASSEMBLY_MAX_WRENCH_N
                if downward_force_n > 0 else None
            ),
        )
        active = True
        search_distance_mm = (
            config.ASSEMBLY_NO_CONTACT_INSERT_DISTANCE_MM
            if search_distance_mm is None
            else float(search_distance_mm)
        )
        if not np.isfinite(search_distance_mm) or search_distance_mm <= 0:
            raise ValueError("下压搜索行程必须是大于 0 的有限毫米值。")
        search_distance_m = search_distance_mm / 1000.0
        start_pose = robot.get_pose_rpy()
        placement_pose = np.asarray(plan.get("place", start_pose), dtype=float).reshape(6)
        base_in_world = robot.validate_base_frame()
        world_from_base = pose_rpy_to_matrix(base_in_world)
        last_motion_sample = {"time": None, "world_z": None}
        down_target = robot.offset_pose_world_z(placement_pose, -search_distance_m)
        down_monitor = {
            "contact": False,
            "error": None,
            "last_print": 0.0,
            "trigger_signed_delta_n": None,
            "trigger_force_n": None,
        }
        # 基线在渐增与采样完成后才绑定；绑定前不判定接触，避免读取未初始化的基线。
        baseline = None

        def monitor_down():
            if down_monitor["contact"] or down_monitor["error"] is not None or baseline is None:
                return
            try:
                checkpoint()
                signed_delta, measured = read_force_delta()
                now = time.monotonic()
                if measured >= config.ASSEMBLY_CONTACT_FORCE_N:
                    down_monitor["contact"] = True
                    down_monitor["trigger_signed_delta_n"] = float(signed_delta)
                    down_monitor["trigger_force_n"] = float(measured)
                    print(
                        f"连续下压检测到接触：Fz−基线={signed_delta:+.2f} N，"
                        f"|ΔFz|={measured:.2f} N；请求停止下压。",
                        flush=True,
                    )
                    robot.robot.stop({})
                elif now - down_monitor["last_print"] >= 0.5:
                    actual = robot.get_pose_rpy()
                    world_z = float((world_from_base @ np.r_[actual[:3], 1.0])[2])
                    previous_t = last_motion_sample["time"]
                    previous_z = last_motion_sample["world_z"]
                    if previous_t is None:
                        speed_text = "首样本"
                    else:
                        elapsed = max(now - previous_t, 1e-6)
                        speed_mm_s = -(world_z - previous_z) / elapsed * 1000.0
                        speed_text = f"下压速度={speed_mm_s:.1f} mm/s"
                    print(
                        f"连续下压监测：Fz−基线={signed_delta:+.2f} N，"
                        f"|ΔFz|={measured:.2f} N，"
                        f"世界Z={world_z*1000:.1f} mm，{speed_text}。",
                        flush=True,
                    )
                    last_motion_sample["time"] = now
                    last_motion_sample["world_z"] = world_z
                    down_monitor["last_print"] = now
            except KeyboardInterrupt:
                down_monitor["error"] = KeyboardInterrupt()
                robot.robot.stop({})
            except Exception as exc:
                down_monitor["error"] = exc
                robot.robot.stop({})

        # Start from zero desired force so the baseline reflects the current
        # unloaded state before a force-driven test descent is requested.
        baseline_samples = []
        for sample_index in range(config.ASSEMBLY_FORCE_BASELINE_SAMPLES):
            _assert_robot_ready(
                robot,
                f"力基线采样 {sample_index + 1}/{config.ASSEMBLY_FORCE_BASELINE_SAMPLES}",
            )
            baseline_samples.append(_read_world_force_z(robot, fc))
            if sample_index + 1 < config.ASSEMBLY_FORCE_BASELINE_SAMPLES:
                time.sleep(config.ASSEMBLY_FORCE_BASELINE_INTERVAL_S)
        baseline = float(np.mean(baseline_samples))
        baseline_range = float(max(baseline_samples) - min(baseline_samples))
        print(
            f"力控监测已启用，世界系 -Z 期望下压力={downward_force_n:.1f} N；"
            f"下压轨迹启动前世界系 Fz 基线={baseline:+.2f} N，"
            f"采样范围=[{min(baseline_samples):+.2f}, {max(baseline_samples):+.2f}] N，"
            f"极差={baseline_range:.2f} N，"
            f"首次接触检测阈值={config.ASSEMBLY_CONTACT_FORCE_N:.1f} N。",
            flush=True,
        )
        if baseline_range > config.ASSEMBLY_FORCE_BASELINE_WARN_RANGE_N:
            print(
                f"警告：力基线极差 {baseline_range:.2f} N 超过配置告警值 "
                f"{config.ASSEMBLY_FORCE_BASELINE_WARN_RANGE_N:.2f} N；"
                "接触反力差值可能受基线波动影响。",
                flush=True,
            )
        _assert_robot_ready(robot, "下压 MoveL 下发前")

        def read_force_delta():
            signed_delta = _read_world_force_z(robot, fc) - baseline
            return signed_delta, abs(signed_delta)

        # Set the force target before starting the NRT MoveL. The controller
        # rejects changing the desired force after the MoveL has stopped
        # (error -19), so keep the same force-control session and target through
        # descent and the existing J6 search.
        plan["insert_desired_downward_force_n"] = downward_force_n
        if downward_force_n > 0:
            ec = {}
            fc.setCartesianDesiredForce(
                [0.0, 0.0, -downward_force_n, 0.0, 0.0, 0.0], ec,
            )
            _check(ec, "下压前设置世界系 -Z 向下期望力")
        print(
            f"下压 MoveL 启动前已设置世界系 -Z 期望力={downward_force_n:.1f} N；"
            f"首次接触检测阈值="
            f"{config.ASSEMBLY_CONTACT_FORCE_N:.1f} N。",
            flush=True,
        )

        previous_motion_callback = robot.motion_callback
        robot.motion_callback = monitor_down
        robot.status_text = "中件连续力反馈下压找接触"
        try:
            robot.move_linear(
                down_target,
                config.ASSEMBLY_INSERT_SPEED_MM_S,
                stop_condition=lambda: down_monitor["contact"] or down_monitor["error"] is not None,
            )
        except Exception:
            if not down_monitor["contact"] and down_monitor["error"] is None:
                raise
        finally:
            robot.motion_callback = previous_motion_callback
        if down_monitor["error"] is not None:
            raise down_monitor["error"]
        # Save the contact result for the following state transition.
        contact = bool(down_monitor["contact"])
        actual_pose = robot.get_pose_rpy()
        # Capture the force after MoveL has stopped. This is diagnostic only and
        # must never gate the existing J6 search path.
        post_stop_force = None
        try:
            post_stop_fz = _read_world_force_z(robot, fc)
            post_stop_delta = post_stop_fz - baseline
            post_stop_force = {
                "fz_n": float(post_stop_fz),
                "delta_fz_n": float(post_stop_delta),
                "abs_delta_fz_n": float(abs(post_stop_delta)),
            }
            plan["insert_force_after_descent_stop"] = post_stop_force
            print(
                f"下压 MoveL 停止后力值：期望 -Z={downward_force_n:.1f} N，"
                f"世界系 Fz={post_stop_fz:+.2f} N，"
                f"相对基线={post_stop_delta:+.2f} N，"
                f"|ΔFz|={abs(post_stop_delta):.2f} N。",
                flush=True,
            )
        except Exception as exc:
            print(f"下压停止后力值读取失败（仅诊断，继续原 J6 流程）：{exc}", flush=True)
        base_in_world = robot.validate_base_frame()
        world_from_base = pose_rpy_to_matrix(base_in_world)
        place_world = world_from_base @ np.r_[placement_pose[:3], 1.0]
        actual_world = world_from_base @ np.r_[actual_pose[:3], 1.0]
        distance = float(place_world[2] - actual_world[2])
        plan["insert_force_diagnostics"] = {
            "desired_downward_force_n": downward_force_n,
            "contact_threshold_n": float(config.ASSEMBLY_CONTACT_FORCE_N),
            "max_wrench_n": float(config.ASSEMBLY_MAX_WRENCH_N),
            "baseline_fz_n": float(baseline),
            "baseline_range_n": float(baseline_range),
            "contact_trigger_signed_delta_fz_n": down_monitor["trigger_signed_delta_n"],
            "contact_trigger_abs_delta_fz_n": down_monitor["trigger_force_n"],
            "post_stop": post_stop_force,
        }
        if not contact:
            if search_distance_mm == config.ASSEMBLY_NO_CONTACT_INSERT_DISTANCE_MM:
                validate_no_contact_depth(distance * 1000.0)
            elif distance * 1000.0 < search_distance_mm - 1.0:
                raise RuntimeError(
                    f"未检测到接触，但测试实际下行仅 {distance*1000.0:.1f} mm，"
                    f"小于配置行程 {search_distance_mm:.1f} mm；保持夹持并停止。"
                )
            print(
                f"place 点以下已走完 {distance*1000:.1f} mm 搜索行程，"
                f"仍未检测到新增 {config.ASSEMBLY_CONTACT_FORCE_N:.1f} N 反力；"
                "跳过 J6 搜索；这不代表已嵌合，后续将保持夹持并等待确认。"
            )
            support_base = plan.get("assembly_support_surface_base")
            if support_base is not None:
                support_world_z = float(
                    (world_from_base @ np.r_[np.asarray(support_base, dtype=float), 1.0])[2]
                )
                actual_grasp_center_base = tool_center(actual_pose)
                actual_grasp_center_world_z = float(
                    (world_from_base @ np.r_[actual_grasp_center_base, 1.0])[2]
                )
                nominal_height_mm = (actual_grasp_center_world_z - support_world_z) * 1000.0
                print(
                    f"实测夹持中心相对视觉支撑面高度={nominal_height_mm:+.1f} mm；"
                    "这不是工件底面间隙，需结合工件外形/夹持点到底面的尺寸判断是否嵌合。",
                    flush=True,
                )
            plan["insert_j6_rotation_deg"] = 0.0
            plan["insert_depth_mm"] = float(distance * 1000.0)
            plan["insert_mode"] = "no_contact_depth_reached"
            return

        if gripper is not None and config.ASSEMBLY_PRE_ROTATION_GRIPPER_OPEN_PERCENT > 0:
            before_gripper = gripper.read_state()
            if before_gripper["grip_state"] == 3:
                raise RuntimeError(
                    f"J6 搜索前 AG95 已报告工件掉落：{before_gripper}；停止旋转。"
                )
            start_position = int(before_gripper["position_per_mille"])
            target_position = calculate_gripper_relax_target(
                start_position,
                config.ASSEMBLY_PRE_ROTATION_GRIPPER_OPEN_PERCENT,
            )
            gripper_state = gripper.move(target_position)
            if gripper_state["grip_state"] == 3:
                raise RuntimeError(
                    f"J6 搜索前微松夹爪后 AG95 报告工件掉落：{gripper_state}；停止旋转。"
                )
            actual_position = int(gripper_state["position_per_mille"])
            print(
                f"J6 前微松夹爪：位置 {start_position}→目标 {target_position}→"
                f"反馈 {actual_position}/1000，"
                f"实际张开变化={(actual_position-start_position)/10.0:.1f}% 全行程，"
                f"夹持状态={gripper_state['grip_state_name']}。",
                flush=True,
            )

        start_joints = robot.get_joints()
        start_j6 = float(start_joints[5])
        j6_limits = read_j6_soft_limits(robot)
        j6_target, rotation_target_label = calculate_j6_rotation_target(
            start_j6,
            config.ASSEMBLY_ROTATION_DIRECTION,
            config.ASSEMBLY_J6_ROTATION_DEG,
            j6_limits,
            config.ASSEMBLY_J6_LIMIT_MARGIN_DEG,
        )
        rotation_force_text = (
            f"J6 旋转期间保持世界系 -Z 期望力={downward_force_n:.1f} N，"
            if downward_force_n > 0
            else "旋转期间不额外施加期望力，只连续 J6 找槽，"
        )
        print(
            f"首次接触阈值 {config.ASSEMBLY_CONTACT_FORCE_N:.1f} N 已达到；"
            f"{rotation_force_text}"
            f"目标={rotation_target_label}，"
            f"速度={config.ASSEMBLY_J6_SPEED_PERCENT:.1f}%；"
            f"旋转阶段峰值与当前力差达到 {config.ASSEMBLY_FORCE_DROP_DELTA_N:.1f} N，"
            f"连续 2 次采样确认后停止；低力兜底仅在旋转力差先达到 "
            f"{config.ASSEMBLY_CONTACT_FORCE_N:.1f} N 后启用。"
        )
        _assert_robot_ready(robot, "启动 J6 对槽旋转")
        target_joints = list(start_joints)
        target_joints[5] = j6_target
        initial_signed_delta, initial_force_delta = read_force_delta()
        plan["insert_force_before_j6"] = {
            "fz_n": float(baseline + initial_signed_delta),
            "delta_fz_n": float(initial_signed_delta),
            "abs_delta_fz_n": float(initial_force_delta),
        }
        print(
            f"J6 启动前力值（仅记录，不改变原启动逻辑）："
            f"期望 -Z={downward_force_n:.1f} N，"
            f"基线={baseline:+.2f} N，"
            f"Fz−基线={initial_signed_delta:+.2f} N，"
            f"|ΔFz|={initial_force_delta:.2f} N。",
            flush=True,
        )
        monitor = {
            "low_since": None,
            "released": False,
            "error": None,
            "last_force": initial_force_delta,
            "peak_force": initial_force_delta,
            "release_armed": initial_force_delta >= config.ASSEMBLY_CONTACT_FORCE_N,
            "drop_confirm_count": 0,
            "last_print": 0.0,
            "last_sample_at": None,
            "sample_count": 0,
            "max_sample_gap_s": 0.0,
            "max_force_read_s": 0.0,
        }
        def monitor_rotation():
            if monitor["released"] or monitor["error"] is not None:
                return
            try:
                checkpoint()
                read_started = time.monotonic()
                signed_delta, measured = read_force_delta()
                now = time.monotonic()
                previous_sample_at = monitor["last_sample_at"]
                if previous_sample_at is not None:
                    monitor["max_sample_gap_s"] = max(
                        monitor["max_sample_gap_s"], now - previous_sample_at,
                    )
                monitor["last_sample_at"] = now
                monitor["sample_count"] += 1
                monitor["max_force_read_s"] = max(
                    monitor["max_force_read_s"], now - read_started,
                )
                was_armed = monitor["release_armed"]
                released, sudden_drop, previous = update_force_release_detector(monitor, measured, now)
                if not was_armed and monitor["release_armed"]:
                    print(
                        f"J6 旋转力差已达到 {config.ASSEMBLY_CONTACT_FORCE_N:.1f} N；"
                        "现在开始启用力突降/持续低力释放判据。",
                        flush=True,
                    )
                if sudden_drop:
                    print(
                        f"检测到确认力下降：旋转峰值 {previous:.2f} N -> 当前 {measured:.2f} N，"
                        f"峰值差 {previous-measured:.2f} N。",
                        flush=True,
                    )
                if released:
                    monitor["released"] = True
                    if sudden_drop:
                        force_drop = previous - measured
                        print(
                            f"旋转峰值与当前力差 {force_drop:.2f} N，连续 2 次采样达到配置阈值 "
                            f"{config.ASSEMBLY_FORCE_DROP_DELTA_N:.1f} N；"
                            "立即停止连续 J6 旋转并按插入成功处理。",
                            flush=True,
                        )
                    else:
                        print(f"力差低于 {config.ASSEMBLY_RELEASE_FORCE_N:.1f} N 已稳定 {config.ASSEMBLY_RELEASE_HOLD_S:.2f} 秒；停止连续 J6 旋转。", flush=True)
                    robot.robot.stop({})
                if time.monotonic() - monitor["last_print"] >= 0.5:
                    actual_j6 = robot.get_joints()[5]
                    rotated_deg = np.degrees(actual_j6 - start_j6)
                    print(
                        f"连续旋转监测：J6实转角={rotated_deg:+.1f}°，"
                        f"Fz−基线={signed_delta:+.2f} N，|ΔFz|={measured:.2f} N，"
                        f"旋转峰值={monitor['peak_force']:.2f} N，"
                        f"峰值差={monitor['peak_force']-measured:.2f} N。",
                        flush=True,
                    )
                    monitor["last_print"] = time.monotonic()
            except KeyboardInterrupt:
                monitor["error"] = KeyboardInterrupt()
                print("J6 力监测收到 Ctrl+C，正在停止机器人。", flush=True)
                robot.robot.stop({})
                try:
                    fc.fcStop({})
                except Exception:
                    pass
            except Exception as exc:
                monitor["error"] = exc
                print(
                    f"J6 力监测失败：{type(exc).__name__}: {exc}；"
                    "正在停止机器人并退出本阶段。",
                    flush=True,
                )
                robot.robot.stop({})
                try:
                    fc.fcStop({})
                except Exception:
                    pass

        previous_motion_callback = robot.motion_callback
        robot.motion_callback = monitor_rotation
        robot.status_text = "中下装配：连续旋转 J6 找槽"
        rotation_start_j6 = robot.get_joints()[5]
        print(
            f"开始 J6 旋转：当前={np.degrees(rotation_start_j6):+.1f}°，"
            f"目标={np.degrees(j6_target):+.1f}°，"
            f"目标变化={np.degrees(j6_target - rotation_start_j6):+.1f}°，"
            f"初始 Fz−基线={initial_signed_delta:+.2f} N，"
            f"|ΔFz|={monitor['last_force']:.2f} N。",
            flush=True,
        )
        try:
            robot.move_joints(
                target_joints,
                speed_percent=config.ASSEMBLY_J6_SPEED_PERCENT,
                position_tolerance_rad=1e-4,
                stop_condition=lambda: monitor["released"] or monitor["error"] is not None,
            )
        except Exception:
            if not monitor["released"] and monitor["error"] is None:
                raise
        finally:
            robot.motion_callback = previous_motion_callback
        final_j6 = robot.get_joints()[5]
        print(
            f"J6 阶段实测：起始={np.degrees(rotation_start_j6):+.1f}°，"
            f"结束={np.degrees(final_j6):+.1f}°，"
            f"变化={np.degrees(final_j6 - rotation_start_j6):+.1f}°，"
            f"检测到力释放={monitor['released']}，"
            f"力样本数={monitor['sample_count']}，"
            f"最大采样间隔={monitor['max_sample_gap_s']:.2f} s，"
            f"最长力读取={monitor['max_force_read_s']:.2f} s。",
            flush=True,
        )
        if monitor["error"] is not None:
            raise monitor["error"]
        if not monitor["released"]:
            raise RuntimeError("J6 连续旋转到软件上限仍未检测到力突降；保持夹持并停止装配。")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            ec = {}
            state = robot.robot.operationState(ec)
            _check(ec, "等待 J6 连续旋转停止")
            if state == sdk.OperationState.idle:
                break
            time.sleep(0.02)
        else:
            raise TimeoutError("检测到入槽力突降后，等待机器人停止超时；不松夹爪。")
        ec = {}
        fc.fcStop(ec)
        _check(ec, "入槽确认后停止装配力控")
        active = False
        actual_j6 = robot.get_joints()[5]
        plan["insert_j6_rotation_deg"] = float(np.degrees(actual_j6 - start_j6))
        plan["insert_depth_mm"] = float(distance * 1000.0)
        plan["insert_mode"] = "force_drop_during_continuous_j6"
    finally:
        if active:
            try:
                fc.fcStop({})
            except Exception:
                pass


def _assembly_xy_offset_base(base_in_world, x_mm, y_mm):
    """Convert jaw-aligned XY millimeters to an offset in robot base coordinates."""
    rotation_world_base = pose_rpy_to_matrix(base_in_world)[:3, :3]
    rotation_world_tool = rotation_world_base @ sr3_rpy_to_rotation(configured_grasp_rpy())
    finger_axis = np.zeros(3)
    finger_axis["xyz".index(config.GRIPPER_FINGER_TOOL_AXIS.lower())] = 1.0
    opening_world = rotation_world_tool @ finger_axis
    opening_world[2] = 0.0
    opening_norm = float(np.linalg.norm(opening_world))
    if not np.isfinite(opening_norm) or opening_norm < 1e-9:
        raise ValueError("夹爪开口方向无法投影到水平面，不能计算装配中心偏移。")
    opening_world /= opening_norm
    perpendicular_world = np.cross([0., 0., 1.], opening_world)
    offset_world = (
        opening_world * float(x_mm) / 1000.0
        + perpendicular_world * float(y_mm) / 1000.0
    )
    return rotation_world_base.T @ offset_world


def assembly_target_base(support_surface_base, clearance_m, base_in_world):
    """Release above the detected support surface with configurable XY centering."""
    xy_offset = _assembly_xy_offset_base(
        base_in_world,
        config.ASSEMBLY_HORIZONTAL_X_OFFSET_MM,
        config.ASSEMBLY_HORIZONTAL_Y_OFFSET_MM,
    )
    vertical_offset = pose_rpy_to_matrix(base_in_world)[:3, :3].T @ np.array([0., 0., clearance_m])
    target = np.asarray(support_surface_base, dtype=float).reshape(3) + xy_offset + vertical_offset
    if not np.isfinite(target).all():
        raise ValueError("装配放置中心包含无效数值；未生成机器人目标位姿。")
    return target


def refine_assembly_target_rgb(robot, camera, model, plan, cam2flange, base_in_world, support_class):
    """Refine support XY from RGB center geometry and aligned D435 depth."""
    if not config.ASSEMBLY_RGB_FINE_LOCALIZATION:
        return np.zeros(2, dtype=float)
    color, depth_frame, _ = camera.get_frames()
    if color is None or depth_frame is None:
        raise RuntimeError("预放置 RGB/深度精定位没有取得有效帧；未继续下降。")
    depth_intrinsics = camera.aligned_depth_intrinsics
    if depth_intrinsics is None:
        raise RuntimeError("预放置精定位缺少对齐到 RGB 的深度内参；未继续下降。")
    actual_pose = robot.get_pose_rpy()
    support_base = np.asarray(plan["assembly_support_surface_base"], dtype=float).reshape(3)
    base_from_camera = pose_rpy_to_matrix(actual_pose) @ np.asarray(cam2flange, dtype=float).reshape(4, 4)
    support_camera = transform_point(np.linalg.inv(base_from_camera), support_base)
    expected_pixel = None
    if np.isfinite(support_camera).all() and support_camera[2] > 0:
        expected_pixel = tuple(float(value) for value in rs.rs2_project_point_to_pixel(
            depth_intrinsics, support_camera.tolist(),
        ))

    def find_part_with_valid_contour(candidates, require_near_prior=False):
        valid = []
        for candidate in candidates:
            if candidate["bbox"] is None:
                continue
            head_center = refine_white_part_head_center_rgb(color, candidate["bbox"])
            body_center = refine_white_part_center_rgb(color, candidate["bbox"])
            if head_center is not None and body_center is not None:
                head_uv = np.asarray(head_center[:2], dtype=float)
                prior_distance = (
                    float(np.linalg.norm(head_uv - np.asarray(expected_pixel)))
                    if expected_pixel is not None else float("inf")
                )
                if require_near_prior and prior_distance > config.ASSEMBLY_RGB_FINE_SEARCH_RADIUS_PX:
                    continue
                valid.append((prior_distance, candidate, head_center, body_center))
        if not valid:
            return None
        if require_near_prior and expected_pixel is not None:
            _, candidate, head_center, body_center = min(valid, key=lambda item: item[0])
            return candidate, head_center, body_center
        _, candidate, head_center, body_center = valid[0]
        return candidate, head_center, body_center

    detection_confidence = config.ASSEMBLY_RGB_FINE_DETECTION_CONFIDENCE
    detections = detect_caps(
        model, color, depth_frame, depth_intrinsics, target_class_name=support_class,
        confidence=detection_confidence,
    )
    selected = find_part_with_valid_contour(detections)
    used_fallback_confidence = False
    used_cross_class_fallback = False
    if selected is None:
        detection_confidence = config.ASSEMBLY_RGB_FINE_FALLBACK_CONFIDENCE
        detections = detect_caps(
            model, color, depth_frame, depth_intrinsics, target_class_name=support_class,
            confidence=detection_confidence,
        )
        selected = find_part_with_valid_contour(detections)
        used_fallback_confidence = True
    if selected is None:
        detection_confidence = config.ASSEMBLY_RGB_FINE_CROSS_CLASS_CONFIDENCE
        detections = detect_caps(
            model, color, depth_frame, depth_intrinsics, target_class_name=None,
            confidence=detection_confidence,
        )
        selected = find_part_with_valid_contour(detections, require_near_prior=True)
        used_fallback_confidence = True
        used_cross_class_fallback = True
    used_rgb_contour_fallback = False
    if selected is None:
        if expected_pixel is not None:
            image_height, image_width = color.shape[:2]
            radius = int(config.ASSEMBLY_RGB_FINE_SEARCH_RADIUS_PX)
            x1 = max(0, round(expected_pixel[0]) - radius)
            y1 = max(0, round(expected_pixel[1]) - radius)
            x2 = min(image_width, round(expected_pixel[0]) + radius)
            y2 = min(image_height, round(expected_pixel[1]) + radius)
            search_bbox = [float(x1), float(y1), float(x2), float(y2)]
            if x2 - x1 >= 12 and y2 - y1 >= 12:
                head_center = refine_white_part_head_center_rgb(color, search_bbox)
                body_center = refine_white_part_center_rgb(color, search_bbox)
                if head_center is not None and body_center is not None:
                    detection = {
                        "name": "RGB轮廓ROI",
                        "confidence": 0.0,
                        "bbox": search_bbox,
                        "point_camera": None,
                        "valid_depth_count": 0,
                    }
                    selected = detection, head_center, body_center
                    used_rgb_contour_fallback = True
        if selected is None:
            diagnostic = color.copy()
            if expected_pixel is not None:
                center = (round(expected_pixel[0]), round(expected_pixel[1]))
                radius = int(config.ASSEMBLY_RGB_FINE_SEARCH_RADIUS_PX)
                cv2.rectangle(
                    diagnostic,
                    (max(0, center[0] - radius), max(0, center[1] - radius)),
                    (min(diagnostic.shape[1] - 1, center[0] + radius),
                     min(diagnostic.shape[0] - 1, center[1] + radius)),
                    (0, 0, 255),
                    2,
                )
                cv2.drawMarker(diagnostic, center, (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
                cv2.putText(
                    diagnostic, "RGB search prior", (max(0, center[0] + 8), max(18, center[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1,
                )
            diagnostic_path = config.DATA_DIR / "assembly_rgb_fine_miss_latest.png"
            diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(diagnostic_path), diagnostic)
            print(f"RGB 精定位漏检诊断图已保存：{diagnostic_path}", flush=True)
            expected_text = (
                f"，RGB 预期位置=({expected_pixel[0]:.1f}, {expected_pixel[1]:.1f})"
                if expected_pixel is not None else ""
            )
            raise RuntimeError(
                f"YOLO 与 RGB 轮廓兜底均未定位到支撑件“{support_class}”"
                f"{expected_text}；保持在上方。"
            )
    detection, refined, body_center = selected
    u, v, _ = refined
    body_u, body_v, _ = body_center
    if used_fallback_confidence:
        if used_rgb_contour_fallback:
            print(
                f"提示：YOLO 类别框未通过轮廓检查，改用粗定位投影点 "
                f"({expected_pixel[0]:.1f}, {expected_pixel[1]:.1f}) 附近的 RGB 白色轮廓 "
                f"({config.ASSEMBLY_RGB_FINE_SEARCH_RADIUS_PX} px ROI)；形状检查通过。",
                flush=True,
            )
        elif used_cross_class_fallback:
            print(
                f"提示：支撑件类别检测不稳定，使用 RGB 跨类别候选 "
                f"({detection['name']}，置信度={detection['confidence']:.3f})；"
                "小圆头和整件白色轮廓检查通过，按已识别支撑件继续测深。",
                flush=True,
            )
        else:
            print(
                f"提示：常规置信度 {config.ASSEMBLY_RGB_FINE_DETECTION_CONFIDENCE:.3f} "
                f"未找到有效白色轮廓，使用兜底阈值 {detection_confidence:.3f}；"
                f"类别置信度={detection['confidence']:.3f}，轮廓检查通过。",
                flush=True,
            )

    def depth_near_pixel(pixel_u, pixel_v):
        radius_px = 6
        return median_depth_point(
            depth_frame,
            depth_intrinsics,
            [round(pixel_u) - radius_px, round(pixel_v) - radius_px,
             round(pixel_u) + radius_px, round(pixel_v) + radius_px],
        )

    head_depth_point, head_depth_count = depth_near_pixel(u, v)
    body_depth_point, body_depth_count = depth_near_pixel(body_u, body_v)
    detection_depth_count = int(detection.get("valid_depth_count", 0))
    part_point_camera = detection.get("point_camera")
    if part_point_camera is not None:
        part_point_camera = np.asarray(part_point_camera, dtype=float).reshape(3)
    if head_depth_point is not None and head_depth_count >= 5:
        point_camera = head_depth_point
        depth_source = f"小圆头局部深度 {head_depth_count} 点"
    elif body_depth_point is not None and body_depth_count >= 5:
        point_camera = body_depth_point
        depth_source = (
            f"整件中心局部深度 {body_depth_count} 点；"
            f"按小圆头与整件中心 XY 重合，头部局部仅 {head_depth_count} 点"
        )
    elif part_point_camera is not None and detection_depth_count >= 5:
        point_camera = part_point_camera
        depth_source = (
            f"整件检测区域深度 {detection_depth_count} 点；"
            f"小圆头/整件中心局部深度={head_depth_count}/{body_depth_count} 点"
        )
    else:
        raise RuntimeError(
            "小圆头和整件中心附近都没有足够的有效深度 "
            f"（小圆头 {head_depth_count} 点，整件中心 {body_depth_count} 点，"
            f"检测框区域 {detection_depth_count} 点）；保持在上方。"
        )
    body_depth_text = ""
    if body_depth_point is not None and body_depth_count >= 5 and head_depth_point is not None and head_depth_count >= 5:
        body_depth_text = (
            f"，整件中心Z={body_depth_point[2]:.3f} m，"
            f"小圆头相对整件ΔZ={head_depth_point[2] - body_depth_point[2]:+.3f} m"
        )
    x1, y1, x2, y2 = map(float, detection["bbox"])
    bbox_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    observed = camera_point_to_base(point_camera, actual_pose, cam2flange)
    world_from_base_rotation = pose_rpy_to_matrix(base_in_world)[:3, :3]
    delta_base = observed - support_base
    delta_world = world_from_base_rotation @ delta_base
    delta_world[2] = 0.0
    visual_delta_base = world_from_base_rotation.T @ delta_world
    fine_trim_base = _assembly_xy_offset_base(
        base_in_world,
        config.ASSEMBLY_RGB_FINE_X_COMPENSATION_MM,
        config.ASSEMBLY_RGB_FINE_Y_COMPENSATION_MM,
    )
    delta = visual_delta_base + fine_trim_base
    visual_delta_world = delta_world
    fine_trim_world = world_from_base_rotation @ fine_trim_base
    fine_trim_world[2] = 0.0
    total_delta_world = world_from_base_rotation @ delta
    total_delta_world[2] = 0.0
    correction_mm = float(np.linalg.norm(total_delta_world) * 1000.0)
    has_manual_trim = float(np.linalg.norm(fine_trim_base)) > 1e-9
    body_center_text = (
        f"整体中心=({body_center[0]:.1f}, {body_center[1]:.1f})，"
        if body_center is not None else ""
    )
    print(
        f"预放置 RGB-D 精定位：小圆头中心像素=({u:.1f}, {v:.1f})，"
        f"深度来源={depth_source}，Z={point_camera[2]:.3f} m{body_depth_text}，"
        f"模型框={detection.get('name', support_class)}"
        f"({float(detection.get('confidence', float('nan'))):.3f})，"
        f"{body_center_text}"
        f"检测框中心=({bbox_center[0]:.1f}, {bbox_center[1]:.1f})，"
        f"视觉修正=({visual_delta_world[0]*1000:+.1f}, {visual_delta_world[1]*1000:+.1f}) mm，"
        f"精定位手动补偿(夹爪X/Y)="
        f"({config.ASSEMBLY_RGB_FINE_X_COMPENSATION_MM:+.1f}, "
        f"{config.ASSEMBLY_RGB_FINE_Y_COMPENSATION_MM:+.1f}) mm，"
        f"对应世界XY=({fine_trim_world[0]*1000:+.1f}, {fine_trim_world[1]*1000:+.1f}) mm，"
        f"最终水平修正=({total_delta_world[0]*1000:+.1f}, {total_delta_world[1]*1000:+.1f}) mm，"
        f"合计={correction_mm:.1f} mm。"
    )
    diagnostic = color.copy()
    cv2.rectangle(diagnostic, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
    cv2.circle(diagnostic, (round(bbox_center[0]), round(bbox_center[1])), 6, (255, 0, 0), 2)
    if body_center is not None:
        cv2.circle(diagnostic, (round(body_center[0]), round(body_center[1])), 6, (0, 165, 255), 2)
        cv2.putText(diagnostic, "body center", (round(body_center[0]) + 8, round(body_center[1]) + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
    cv2.circle(diagnostic, (round(u), round(v)), 7, (0, 0, 255), 2)
    cv2.putText(diagnostic, "box center", (round(bbox_center[0]) + 8, round(bbox_center[1])),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
    cv2.putText(diagnostic, f"head depth {point_camera[2]:.3f}m",
                (round(u) + 8, round(v) - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    diagnostic_path = config.DATA_DIR / "assembly_rgb_fine_latest.png"
    diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(diagnostic_path), diagnostic)
    print(f"RGB 精定位诊断图已保存：{diagnostic_path}")
    if correction_mm <= config.ASSEMBLY_RGB_FINE_ACCEPT_ERROR_MM and not has_manual_trim:
        print("RGB 精定位残差在容差内，不需要水平微调。")
        return delta
    if correction_mm <= config.ASSEMBLY_RGB_FINE_ACCEPT_ERROR_MM and has_manual_trim:
        print("已配置精定位手动补偿，应用补偿并更新预放置位。", flush=True)
    for name in ("place", "pre_place", "place_lift"):
        plan[name] = np.asarray(plan[name], dtype=float).copy()
        plan[name][:3] += delta
    robot.move_cartesian_joints(plan["pre_place"])
    return delta


def append_log(payload):
    config.ASSEMBLY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with config.ASSEMBLY_LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False,
                                default=lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value)) + "\n")


def load_observation_joints(path=None):
    """Load the saved observation joints shared with the automatic grasp project."""
    pose_path = config.AUTO_START_POSE_PATH if path is None else path
    try:
        saved = json.loads(pose_path.read_text(encoding="utf-8"))
        joints = np.asarray(saved["joints_rad"], dtype=float)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f"读取已保存的观察位失败：{pose_path}。请先运行 auto_grasp 记录观察位，或检查该 JSON 文件。"
        ) from exc
    if joints.shape != (6,) or not np.all(np.isfinite(joints)):
        raise RuntimeError(f"观察位文件中的 joints_rad 必须是 6 个有限弧度值：{pose_path}")
    return joints.tolist()


def initialize_observation_pose(robot, gripper, start_joints):
    """Move to the saved observation joints and open the gripper."""
    robot.status_text = "回到已保存的观察位"
    robot.move_joints(start_joints)
    robot.status_text = "观察位张开夹爪"
    return gripper.open()


def initialize_resume_after_middle(robot, gripper, start_joints, checkpoint):
    """Release a confirmed inserted middle part in place, retreat, then return to view.

    `--resume-after-middle` 只假设“中→下已装好”，并不保证机械臂此刻停在插入位：
      - 已在观察位（如刚跑完一轮或正常开机）：无需松爪/竖直抬升，直接进入“上→中”；
      - 仍在插入位：按原流程松爪 → 世界 Z 竖直抬升 60 mm → 关节运动回观察位；
      - 位于其它姿态且竖直抬升轨迹不可达/穿越奇异点：跳过该 MoveL，直接关节运动回观察位。
    """
    checkpoint()
    current_joints = np.asarray(robot.get_joints(), dtype=float).reshape(6)
    observation_joints = np.asarray(start_joints, dtype=float).reshape(6)
    joint_gap = float(np.max(np.abs(current_joints - observation_joints)))
    if joint_gap <= float(config.JOINT_TOLERANCE_RAD):
        print(
            f"恢复模式：当前关节已在观察位附近（最大偏差 {joint_gap:.4f} rad ≤ "
            f"{float(config.JOINT_TOLERANCE_RAD):.3f} rad），跳过原地松爪/竖直抬升。",
            flush=True,
        )
        robot.status_text = "恢复中下装配：已在观察位，张开夹爪"
        return gripper.open()

    robot.status_text = "恢复中下装配：原地松开已插入的中件"
    state = gripper.open()
    checkpoint()
    current_pose = robot.get_pose_rpy()
    retreat_pose = robot.offset_pose_world_z(current_pose, config.AUTO_PLACE_LIFT_M)
    can_retreat = True
    try:
        robot.check_linear_path(current_pose, robot.get_joints(), retreat_pose)
    except Exception as exc:
        can_retreat = False
        print(
            f"提示：当前位姿沿世界 Z 竖直抬升 {config.AUTO_PLACE_LIFT_M * 1000:.0f} mm "
            f"不可用（{exc}）；跳过竖直抬升，直接关节运动回观察位。",
            flush=True,
        )
    if can_retreat:
        robot.status_text = "恢复中下装配：竖直抬升离开"
        robot.move_linear(retreat_pose, config.AUTO_PLACE_LIFT_SPEED_MM_S)
    robot.status_text = "恢复中下装配：返回观察位"
    robot.move_joints(start_joints)
    return state


def main(resume_after_middle=False):
    clearance = validate_assembly_config()
    if not config.AUTO_GRASP_MOTION:
        raise RuntimeError("装配需要真实抓放；请先在 config.py 启用 AUTO_GRASP_MOTION。")
    cam2flange = load_cam2flange()
    model = load_cap_detector()
    validate_assembly_classes(model.names)
    robot, camera = SR3Robot(), D435Camera()
    support_class = (
        config.ASSEMBLY_MID_CLASS if resume_after_middle else config.ASSEMBLY_BASE_CLASS
    )
    source_class = None
    support_surface = None
    stage = "support"
    completed = 1 if resume_after_middle else 0
    stable_points = []
    stable_name = None
    gripper = None
    last_pump_at = 0.0

    def checkpoint():
        try:
            key = cv2.waitKey(1) & 0xFF
            window_closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error as exc:
            raise KeyboardInterrupt("装配窗口已关闭") from exc
        if key in (ord("q"), ord("Q"), 27) or window_closed:
            raise KeyboardInterrupt
        if msvcrt.kbhit() and msvcrt.getwch() in ("q", "Q", "\x1b", "\x03"):
            raise KeyboardInterrupt

    def pump():
        nonlocal last_pump_at
        checkpoint()
        now = time.monotonic()
        if now - last_pump_at < 0.08:
            return
        last_pump_at = now
        frame, _, _ = camera.get_frames()
        if frame is not None:
            status = robot.status_text or ("夹爪通讯/等待中" if gripper is not None else "装配准备中")
            draw_texts(frame, [(f"{status} | 已完成装配 {completed}/2 | Q 退出", (12, 8), 22, (0, 220, 255), 1)])
            cv2.imshow(WINDOW, frame)

    try:
        start_joints = load_observation_joints()
        robot.connect()
        base_in_world = robot.validate_base_frame()
        camera.start()
        configure_display_window(WINDOW)
        cv2.imshow(WINDOW, np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), dtype=np.uint8))
        robot.pump_callback = pump
        config.OPERATE_MODE = "automatic"
        robot.prepare_motion()
        gripper = AG95Gripper(robot)
        gripper.pump_callback = pump
        if gripper.read_state()["init_state"] != 1:
            gripper.initialize(full_calibration=False)
        if resume_after_middle:
            print(
                "恢复模式：按中件已插入下件处理。将在当前位置松开夹爪、竖直抬升，"
                "然后只执行抓上件并放到中件上。"
            )
            initialize_resume_after_middle(robot, gripper, start_joints, checkpoint)
        else:
            initialize_observation_pose(robot, gripper, start_joints)
        print("已回到文件中保存的观察关节角（rad）：", np.round(start_joints, 5).tolist())
        print("已在观察位张开夹爪；该位姿将作为后续各轮返回位置。")

        if resume_after_middle:
            print(f"继续装配：抓{config.ASSEMBLY_TOP_CLASS}放到{config.ASSEMBLY_MID_CLASS}上。")
        else:
            print(
                f"装配顺序：抓{config.ASSEMBLY_MID_CLASS}放到{config.ASSEMBLY_BASE_CLASS}，"
                f"再抓{config.ASSEMBLY_TOP_CLASS}放到{config.ASSEMBLY_MID_CLASS}上。"
            )
        print(f"支撑件顶面上方 {clearance*1000:.1f} mm 松开；按 Q/Esc/Ctrl+C 停止。")
        if not resume_after_middle:
            print("开始时请把下、中、上分开放在相机可见区域。抓取、放置将使用配置的垂直朝下姿态及 X/Y/Z 抓取补偿。")

        while completed < 2:
            checkpoint()
            color, depth, _ = camera.get_frames()
            if color is None or depth is None:
                continue
            target_name = support_class if stage == "support" else source_class
            candidates = detect_caps(model, color, depth, camera.aligned_depth_intrinsics,
                                     target_class_name=target_name)
            canvas = draw_caps(color, candidates)
            action = "识别支撑顶面" if stage == "support" else "识别待装配件"
            draw_texts(canvas, [(f"第 {completed+1}/2 次装配：{action} {target_name} | Q 退出", (12, 8), 22, (0, 220, 255), 1)])
            cv2.imshow(WINDOW, canvas)
            checkpoint()
            candidate = next((item for item in candidates if item["point_camera"] is not None), None)
            if candidate is None:
                stable_points, stable_name = [], None
                continue
            point = np.asarray(candidate["point_camera"], dtype=float)
            if stable_name != candidate["name"] or (stable_points and np.linalg.norm(point-stable_points[-1]) > config.AUTO_GRASP_STABILITY_M):
                stable_points = []
            stable_name = candidate["name"]
            stable_points = (stable_points + [point])[-config.AUTO_GRASP_STABLE_FRAMES:]
            if len(stable_points) < config.AUTO_GRASP_STABLE_FRAMES:
                continue

            before = robot.get_pose_rpy()
            capture_color, capture_depth, _ = camera.get_frames()
            after = robot.get_pose_rpy()
            position_change_m, angle_change_deg = robot._pose_error(before, after)
            if capture_color is None or capture_depth is None or position_change_m > .001 or angle_change_deg > .5:
                stable_points = []
                continue
            mean_point = np.mean(stable_points, axis=0)
            fresh = detect_caps(model, capture_color, capture_depth, camera.aligned_depth_intrinsics,
                                target_class_name=target_name)
            candidate = next((item for item in fresh if item["point_camera"] is not None and
                              np.linalg.norm(item["point_camera"]-mean_point) <= config.AUTO_GRASP_STABILITY_M), None)
            if candidate is None:
                stable_points = []
                continue

            if stage == "support":
                support_surface = camera_point_to_base(
                    correct_target_point_camera(candidate["point_camera"]), after, cam2flange
                )
                print(f"视觉定位 {support_class} 顶面：", np.round(support_surface, 4).tolist())
                if support_class == config.ASSEMBLY_BASE_CLASS:
                    source_class = config.ASSEMBLY_MID_CLASS
                else:
                    source_class = config.ASSEMBLY_TOP_CLASS
                stage = "source"
                stable_points = []
                continue

            base_pose = robot.validate_base_frame()
            grasp_point = grasp_target_base(candidate["point_camera"], after, cam2flange, base_pose)
            assembly_point = assembly_target_base(support_surface, clearance, base_pose)
            plan = plan_cycle(robot, candidate["point_camera"], after, cam2flange, np.r_[assembly_point, 0, 0, 0])
            # plan_cycle's normal placement is a flange pose. Replace with the stack target,
            # while retaining the same configured vertical tool orientation and offsets.
            reference = after.copy()
            reference[3:] = configured_grasp_rpy()
            plan["place"] = flange_pose_for_grasp(assembly_point, reference)
            plan["assembly_support_surface_base"] = np.asarray(support_surface, dtype=float).copy()
            plan["assembly_support_class"] = support_class
            plan["release_clearance_m"] = float(clearance)
            plan["pre_place"] = robot.offset_pose_world_z(plan["place"], config.AUTO_PLACE_APPROACH_M)
            plan["place_lift"] = robot.offset_pose_world_z(plan["place"], config.AUTO_PLACE_LIFT_M)
            for pose_name in ("grasp", "pre_grasp", "grasp_lift", "place", "pre_place", "place_lift"):
                pose_value = np.asarray(plan[pose_name], dtype=float)
                if pose_value.shape != (6,) or not np.isfinite(pose_value).all():
                    raise ValueError(f"规划位姿 {pose_name} 含无效数值；已取消本次运动。")
            force_guided_insert = (
                source_class == config.ASSEMBLY_MID_CLASS
                and support_class == config.ASSEMBLY_BASE_CLASS
            )
            if force_guided_insert:
                plan["force_guided_insert"] = True
                plan["rgb_fine_localization"] = bool(config.ASSEMBLY_RGB_FINE_LOCALIZATION)
            payload = {
                "timestamp": datetime.now().isoformat(timespec="seconds"), "class": source_class,
                "support_class": support_class, "candidate": candidate, "plan": plan,
                "grasp_center": grasp_point, "assembly_center": assembly_point,
                "release_clearance_m": clearance,
                "grasp_orientation_rpy": configured_grasp_rpy(),
                "compensation_mm": {"x": config.GRASP_HORIZONTAL_X_COMPENSATION_MM,
                                    "y": config.GRASP_HORIZONTAL_Y_COMPENSATION_MM,
                                    "z": config.GRASP_VERTICAL_COMPENSATION_MM},
                "assembly_offset_mm": {"x": config.ASSEMBLY_HORIZONTAL_X_OFFSET_MM,
                                       "y": config.ASSEMBLY_HORIZONTAL_Y_OFFSET_MM},
                "assembly_rgb_fine_compensation_mm": {
                    "x": config.ASSEMBLY_RGB_FINE_X_COMPENSATION_MM,
                    "y": config.ASSEMBLY_RGB_FINE_Y_COMPENSATION_MM,
                },
                "result": "failure",
            }
            try:
                payload["gripper"] = _execute(
                    robot, gripper, plan, start_joints, checkpoint,
                    camera=camera, model=model, cam2flange=cam2flange,
                )
                payload["result"] = "assembled"
                completed += 1
                print(f"{source_class} 已放到 {support_class} 上方。")
                support_class = source_class
                stage = "support"
            except BaseException as exc:
                if plan.get("insertion_state") == "SAFE_HOLD":
                    payload["result"] = "safe_hold"
                payload["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                append_log(payload)
            stable_points = []
        print(f"三件套装配流程完成，已完成 {completed}/2 次实体装配。")
    finally:
        robot.pump_callback = None
        if robot.robot is not None:
            try:
                robot.robot.stop({})
            except Exception:
                pass
        try:
            camera.stop()
        except Exception as exc:
            print(f"D435 停止时发生清理错误：{exc}；继续清理窗口和 SR3 连接。", flush=True)
        try:
            cv2.destroyAllWindows()
        except Exception as exc:
            print(f"关闭视觉窗口时发生清理错误：{exc}；继续断开 SR3。", flush=True)
        try:
            robot.disconnect()
        except Exception as exc:
            print(f"断开 SR3 时发生清理错误：{exc}", flush=True)


def _execute(robot, gripper, plan, start_joints, checkpoint, *, camera=None, model=None, cam2flange=None):
    def step(label, action):
        robot.status_text = label
        checkpoint()
        return action()

    step("张开夹爪", gripper.open)
    if plan.get("force_guided_insert"):
        step(
            "空夹爪时标定力传感器",
            lambda: calibrate_force_sensor_with_toolset_load(robot),
        )
        plan["force_sensor_calibrated"] = True
    step("移动到组件上方", lambda: robot.move_cartesian_joints(plan["pre_grasp"]))
    step("垂直下降抓取", lambda: robot.move_linear(plan["grasp"], config.AUTO_APPROACH_SPEED_MM_S))
    state = step("夹紧组件", gripper.close)
    grip_state = state.get("grip_state")
    if grip_state == 3:
        raise RuntimeError(f"AG95 报告组件已掉落，停止转运：{state}")
    if grip_state == 1:
        print(
            "提示：AG95 反馈‘到达位置’而非‘夹住物体’，但这不一定代表夹空；"
            f"位置反馈={state.get('position_per_mille')}‰。按人工确认的装配流程继续抬升，请观察实物。"
        )
    elif grip_state != 2:
        raise RuntimeError(f"AG95 返回无法识别的夹持状态，停止转运：{state}")
    step("垂直抬升", lambda: robot.move_linear(plan["grasp_lift"], config.AUTO_LIFT_SPEED_MM_S))
    step("回起始观察位", lambda: robot.move_joints(start_joints))
    step("移动到装配点上方", lambda: robot.move_cartesian_joints(plan["pre_place"]))
    if plan.get("rgb_fine_localization"):
        if camera is None or model is None or cam2flange is None:
            raise RuntimeError("装配精定位缺少相机/模型/手眼参数；未继续下降。")
        fine_view_pose = robot.offset_pose_world_z(
            plan["pre_place"], config.ASSEMBLY_RGB_FINE_VIEW_LIFT_MM / 1000.0,
        )
        step(
            "移动到较远的 RGB-D 精定位观察位",
            lambda: robot.move_cartesian_joints(fine_view_pose),
        )
        step(
            "预放置 RGB 精定位",
            lambda: refine_assembly_target_rgb(
                robot, camera, model, plan, cam2flange,
                robot.validate_base_frame(), plan["assembly_support_class"],
            ),
        )
    if plan.get("force_guided_insert"):
        step(
            "力控找接触并旋转 J6 对槽",
            lambda: run_middle_insert_for_assembly(robot, plan, checkpoint, gripper=gripper),
        )
        if plan.get("insertion_verified") is not True:
            raise AssemblyHoldError("中下装配未明确验证成功；保持夹持，不松爪。")
    else:
        step("垂直套入", lambda: robot.move_linear(plan["place"], config.AUTO_PLACE_SPEED_MM_S))
    step("松开组件", gripper.open)
    step("离开装配点", lambda: robot.move_linear(plan["place_lift"], config.AUTO_PLACE_LIFT_SPEED_MM_S))
    step("返回起点", lambda: robot.move_joints(start_joints))
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SR3 三件套视觉装配")
    parser.add_argument(
        "--resume-after-middle",
        action="store_true",
        help="中件已插入下件后，从当前插入位松爪并继续装配上件",
    )
    main(resume_after_middle=parser.parse_args().resume_after_middle)
