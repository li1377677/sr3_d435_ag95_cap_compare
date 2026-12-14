# -*- coding: utf-8 -*-

import numpy as np
import time
from datetime import datetime, timezone

from sr3_robot import _check


def read_current_toolset_load(robot):
    """Read and report the active RobotAssist load parameters."""
    ec = {}
    toolset = robot.robot.toolset(ec)
    _check(ec, "读取当前工具负载")
    load = getattr(toolset, "load", None)
    if load is None:
        raise RuntimeError("当前工具组没有负载对象，无法标定力传感器。")

    try:
        mass_kg = float(load.mass)
        cog_m = np.asarray(load.cog, dtype=float)
        inertia_kg_m2 = np.asarray(load.inertia, dtype=float)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"无法读取力传感器标定所需的负载参数：{exc}") from exc
    if (
        cog_m.shape != (3,)
        or inertia_kg_m2.shape != (3,)
        or not np.isfinite(mass_kg)
        or mass_kg < 0
        or not np.isfinite(cog_m).all()
        or not np.isfinite(inertia_kg_m2).all()
    ):
        raise RuntimeError(
            "力传感器标定所需的工具负载参数无效："
            f"mass={mass_kg}, cog={cog_m.tolist()}, inertia={inertia_kg_m2.tolist()}"
        )
    print(
        "读取 RobotAssist 当前工具负载："
        f"质量={mass_kg:.6f} kg，质心={np.round(cog_m, 6).tolist()} m，"
        f"惯量={np.round(inertia_kg_m2, 8).tolist()} kg·m²。",
        flush=True,
    )
    return toolset, load


def calibrate_force_sensor_with_toolset_load(robot):
    """Reapply the active toolset, then calibrate all force-sensor axes."""
    toolset, load = read_current_toolset_load(robot)

    ec = {}
    robot.robot.setToolset(toolset, ec)
    _check(ec, "将当前工具负载设置为力传感器标定负载")
    ec = {}
    robot.robot.calibrateForceSensor(True, 0, ec)
    _check(ec, "全轴力传感器标定")
    time.sleep(0.12)
    print("全轴力传感器标定命令完成。", flush=True)
    return load


def set_force_control_load(fc, load):
    """Pass the already reported toolset load into the force-control module."""
    ec = {}
    fc.setLoad(load, ec)
    _check(ec, "设置非实时力控负载")
    print("非实时力控负载设置成功（SDK 返回无错误）。", flush=True)


def _read_feedback(robot, fc):
    sdk = robot.sdk
    joint_torque = sdk.PyTypeVectorDouble()
    external_torque = sdk.PyTypeVectorDouble()
    cart_torque = sdk.PyTypeVectorDouble()
    cart_force = sdk.PyTypeVectorDouble()
    ec = {}
    fc.getEndTorque(
        sdk.FrameType.world,
        joint_torque,
        external_torque,
        cart_torque,
        cart_force,
        ec,
    )
    _check(ec, "读取世界系末端力反馈")
    return cart_force, cart_torque


def read_cartesian_force(robot, fc):
    """Legacy XYZ-only contract, kept for the existing assembly/regression code."""
    cart_force, _ = _read_feedback(robot, fc)
    values = np.asarray(list(cart_force.content()), dtype=float)
    if values.size < 3 or not np.isfinite(values[:3]).all():
        raise RuntimeError(f"末端力反馈无效：{values.tolist()}")
    return values[:3]


def read_cartesian_wrench(robot, fc):
    """Read one world-frame sample. Torque reference point follows the SDK.

    Timestamps bracket the host API call, not the controller's sensor timestamp.
    Values are unfiltered and no gravity/bias compensation is added here.
    """
    started = time.monotonic()
    timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    cart_force, cart_torque = _read_feedback(robot, fc)
    completed = time.monotonic()
    force = np.asarray(list(cart_force.content()), dtype=float)
    torque = np.asarray(list(cart_torque.content()), dtype=float)
    if force.shape != (3,) or torque.shape != (3,):
        raise RuntimeError(f"六维力反馈长度异常：F={force.tolist()}, T={torque.tolist()}")
    if not np.isfinite(force).all() or not np.isfinite(torque).all():
        raise RuntimeError("六维力反馈包含 NaN 或 Inf")
    return {
        "timestamp_utc": timestamp,
        "host_started_monotonic_s": started,
        "host_completed_monotonic_s": completed,
        "read_duration_s": completed - started,
        "frame": "world",
        "force_n": force.tolist(),
        "torque_nm": torque.tolist(),
    }
