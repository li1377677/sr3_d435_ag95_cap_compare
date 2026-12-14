# -*- coding: utf-8 -*-
"""Vertical grasp planning and one-cycle execution, independent of camera/UI."""
import json
import numpy as np

import config
from geometry import (camera_point_to_base, correct_target_point_camera,
                      configured_grasp_rpy, flange_pose_for_grasp, pose_rpy_to_matrix)


def tool_center(pose):
    transform = pose_rpy_to_matrix(pose)
    return transform[:3, 3] + transform[:3, :3] @ np.asarray(config.GRIPPER_GRASP_OFFSET_TOOL_M)


def load_place_pose():
    data = json.loads(config.PLACE_POSE_PATH.read_text(encoding="utf-8"))
    if data.get("unit") != "m_rad" or data.get("frame") != "SR3 flange in base":
        raise ValueError("放置点坐标格式错误，请重新运行 teach_place.py")
    if not np.allclose(data.get("base_frame_rpy_deg", []), config.BASE_FRAME_RPY_DEG):
        raise ValueError("放置点基座配置与当前配置不同，请重新示教")
    pose = np.asarray(data["pose_rpy"], dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError("放置点必须是六个有限数值")
    return pose


def grasp_target_base(point_camera, observation_pose, cam2flange, base_in_world):
    """Apply local horizontal XY and world-vertical Z compensation to the target."""
    point_base = camera_point_to_base(correct_target_point_camera(point_camera), observation_pose, cam2flange)
    rotation_world_base = pose_rpy_to_matrix(base_in_world)[:3, :3]
    rotation_base_tool = pose_rpy_to_matrix(np.r_[np.zeros(3), configured_grasp_rpy()])[:3, :3]
    rotation_world_tool = rotation_world_base @ rotation_base_tool
    finger_axis_tool = np.zeros(3)
    finger_axis_tool["xyz".index(config.GRIPPER_FINGER_TOOL_AXIS.lower())] = 1.0
    opening_world = rotation_world_tool @ finger_axis_tool
    opening_world[2] = 0.0
    opening_norm = float(np.linalg.norm(opening_world))
    if opening_norm < 1e-9:
        raise ValueError("夹爪开口方向无法投影到水平面")
    opening_world /= opening_norm
    perpendicular_world = np.cross([0.0, 0.0, 1.0], opening_world)
    world_offset = (
        opening_world * config.GRASP_HORIZONTAL_X_COMPENSATION_MM / 1000.0
        + perpendicular_world * config.GRASP_HORIZONTAL_Y_COMPENSATION_MM / 1000.0
        + np.array([0.0, 0.0, -config.GRASP_VERTICAL_COMPENSATION_MM / 1000.0])
    )
    return point_base + rotation_world_base.T @ world_offset


def plan_cycle(robot, point_camera, observation_pose, cam2flange, place_pose):
    point_base = grasp_target_base(point_camera, observation_pose, cam2flange, robot.validate_base_frame())
    reference = np.asarray(observation_pose, dtype=float).copy()
    reference[3:] = configured_grasp_rpy()
    grasp = flange_pose_for_grasp(point_base, reference)
    return {
        "object_base": point_base,
        "grasp": grasp,
        "pre_grasp": robot.offset_pose_world_z(grasp, config.AUTO_GRASP_APPROACH_M),
        "grasp_lift": robot.offset_pose_world_z(grasp, config.AUTO_GRASP_LIFT_M),
        "place": np.asarray(place_pose, dtype=float).copy(),
        "pre_place": robot.offset_pose_world_z(place_pose, config.AUTO_PLACE_APPROACH_M),
        "place_lift": robot.offset_pose_world_z(place_pose, config.AUTO_PLACE_LIFT_M),
    }


def execute_cycle(robot, gripper, plan, start_joints, checkpoint):
    """No recovery moves on failure. Caller's finally stops the controller."""
    def step(label, action):
        robot.status_text = label
        checkpoint()
        return action()

    step("张开夹爪", gripper.open)
    step("到抓取上方", lambda: robot.move_cartesian_joints(plan["pre_grasp"]))
    step("垂直下降抓取", lambda: robot.move_linear(plan["grasp"], config.AUTO_APPROACH_SPEED_MM_S))
    state = step("夹紧盖子", gripper.close)
    print("夹爪闭合反馈：", state)
    if state["grip_state"] != 2:
        print("提示：夹爪未确认持物，继续本次放置流程，请观察实物。")
    step("垂直抬升", lambda: robot.move_linear(plan["grasp_lift"], config.AUTO_LIFT_SPEED_MM_S))
    step("经起始位置转场", lambda: robot.move_joints(start_joints))
    step("到放置上方", lambda: robot.move_cartesian_joints(plan["pre_place"]))
    step("下降到放置点", lambda: robot.move_linear(plan["place"], config.AUTO_PLACE_SPEED_MM_S))
    step("松开盖子", gripper.open)
    step("离开放置点", lambda: robot.move_linear(plan["place_lift"], config.AUTO_PLACE_LIFT_SPEED_MM_S))
    step("回到起始关节位置", lambda: robot.move_joints(start_joints))
    checkpoint()
    return state
