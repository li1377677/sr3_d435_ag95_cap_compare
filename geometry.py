# -*- coding: utf-8 -*-
"""眼在手上坐标变换和 D435 深度点计算。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyrealsense2 as rs
from scipy.spatial.transform import Rotation

import config


def sr3_rpy_to_rotation(rpy: np.ndarray | list[float]) -> np.ndarray:
    """将 SR3 的 [rx, ry, rz] 转成旋转矩阵。"""
    values = np.asarray(rpy, dtype=float).reshape(3)
    # posture() 的三个字段就是 [rx, ry, rz]，与 SDK 的姿态转换函数一致。
    return Rotation.from_euler("xyz", values).as_matrix()


def rotation_to_sr3_rpy(rotation: np.ndarray) -> np.ndarray:
    """将旋转矩阵转换回 SR3 的 [rx, ry, rz]。"""
    return Rotation.from_matrix(np.asarray(rotation, dtype=float)).as_euler("xyz")


def configured_grasp_rpy() -> np.ndarray:
    """Return the vertical grasp orientation with a local tool-Z rotation applied."""
    base_rotation = sr3_rpy_to_rotation(config.VERTICAL_GRASP_RPY)
    tool_z_rotation = Rotation.from_euler(
        "z", float(config.GRASP_TOOL_Z_ROTATION_DEG), degrees=True
    ).as_matrix()
    return rotation_to_sr3_rpy(base_rotation @ tool_z_rotation)


def pose_rpy_to_matrix(pose: np.ndarray | list[float]) -> np.ndarray:
    values = np.asarray(pose, dtype=float).reshape(6)
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = sr3_rpy_to_rotation(values[3:])
    transform[:3, 3] = values[:3]
    return transform


def quaternion_pose_to_matrix(pose: np.ndarray | list[float]) -> np.ndarray:
    values = np.asarray(pose, dtype=float).reshape(7)
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
    transform[:3, 3] = values[:3]
    return transform


def matrix_to_pose_rpy(transform: np.ndarray) -> np.ndarray:
    result = np.asarray(transform, dtype=float)
    if result.shape != (4, 4):
        raise ValueError("齐次变换必须是 4x4")
    return np.concatenate(
        [result[:3, 3], rotation_to_sr3_rpy(result[:3, :3])]
    )


def base_pose_to_world_pose(
    pose_base: np.ndarray | list[float], base_in_world: np.ndarray | list[float]
) -> np.ndarray:
    """Convert a flange pose in the robot base frame to the SDK world frame."""
    return matrix_to_pose_rpy(
        pose_rpy_to_matrix(base_in_world) @ pose_rpy_to_matrix(pose_base)
    )


def rebase_pose(
    pose: np.ndarray | list[float],
    source_base_in_world: np.ndarray | list[float],
    target_base_in_world: np.ndarray | list[float],
) -> np.ndarray:
    """Express a pose in a new base frame while preserving its world pose."""
    transform_world_pose = (
        pose_rpy_to_matrix(source_base_in_world) @ pose_rpy_to_matrix(pose)
    )
    transform_world_target_base = pose_rpy_to_matrix(target_base_in_world)
    return matrix_to_pose_rpy(
        np.linalg.inv(transform_world_target_base) @ transform_world_pose
    )


def transform_point(transform: np.ndarray, point: np.ndarray | list[float]) -> np.ndarray:
    point_h = np.append(np.asarray(point, dtype=float).reshape(3), 1.0)
    return (np.asarray(transform, dtype=float) @ point_h)[:3]


def load_cam2flange(path: Path = config.CAM2FLANGE_PATH) -> np.ndarray:
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"没有找到手眼标定文件：{path}，请先运行 handeye_calibrate.py。"
        )
    transform = np.asarray(np.load(path), dtype=float)
    if transform.shape != (4, 4) or not np.allclose(transform[3], [0, 0, 0, 1]):
        raise ValueError(f"手眼标定文件格式错误：{path}")
    report_path = path.parent / "calibration_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        mode = str(report.get("pose_rotation_mode", ""))
        if not mode.startswith("SR3 SDK xyz"):
            raise RuntimeError(
                "当前手眼标定使用了旧版反转姿态约定，不能与运行时 SDK 姿态混用；"
                "请按新的 handeye_calibrate.py 重新采集并标定。"
            )
        square_m = report.get("chessboard_square_m")
        if square_m is not None and abs(float(square_m) - config.CHESSBOARD_SQUARE_M) > 1e-6:
            raise RuntimeError(
                "手眼标定使用的棋盘格尺寸与当前配置不一致："
                f"标定={float(square_m) * 1000:.1f} mm，"
                f"当前={config.CHESSBOARD_SQUARE_M * 1000:.1f} mm；请重新标定。"
            )
        position_rms = report.get("position_rms_m")
        rotation_rms = report.get("rotation_rms_deg")
        if position_rms is not None and rotation_rms is not None:
            print(
                f"当前标定残差：位置 RMS={float(position_rms) * 1000:.2f} mm，"
                f"旋转 RMS={float(rotation_rms):.2f} 度（不代表实际抓取误差）。"
            )
        if position_rms is not None and float(position_rms) > config.HAND_EYE_POSITION_RMS_TOLERANCE_M:
            raise RuntimeError(
                "当前手眼标定位置 RMS 超过项目门槛："
                f"{float(position_rms) * 1000:.2f} mm > "
                f"{config.HAND_EYE_POSITION_RMS_TOLERANCE_M * 1000:.2f} mm；请重新标定。"
            )
        if rotation_rms is not None and float(rotation_rms) > config.HAND_EYE_ROTATION_RMS_TOLERANCE_DEG:
            raise RuntimeError(
                "当前手眼标定旋转 RMS 超过项目门槛："
                f"{float(rotation_rms):.2f} 度 > "
                f"{config.HAND_EYE_ROTATION_RMS_TOLERANCE_DEG:.2f} 度；请重新标定。"
            )
    return transform


def camera_point_to_base(
    point_camera: np.ndarray, flange_pose_rpy: np.ndarray, cam2flange: np.ndarray
) -> np.ndarray:
    """P_base = T_base_flange * T_flange_camera * P_camera。"""
    transform_base_flange = pose_rpy_to_matrix(flange_pose_rpy)
    return transform_point(transform_base_flange @ cam2flange, point_camera)


def camera_vector_to_base(
    vector_camera: np.ndarray, flange_pose_rpy: np.ndarray, cam2flange: np.ndarray
) -> np.ndarray:
    """Transform a direction from camera coordinates into the robot base frame."""
    rotation = (
        pose_rpy_to_matrix(flange_pose_rpy) @ np.asarray(cam2flange, dtype=float)
    )[:3, :3]
    vector = rotation @ np.asarray(vector_camera, dtype=float).reshape(3)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("相机方向向量无效")
    return vector / norm


def camera_pixel_to_base_plane(
    pixel: tuple[float, float],
    plane_point_base: np.ndarray,
    flange_pose_rpy: np.ndarray,
    cam2flange: np.ndarray,
    intrinsics: Any,
    base_in_world_rpy: np.ndarray,
) -> np.ndarray:
    """Intersect an RGB ray with the world-horizontal plane through a known base point."""
    ray_camera = np.asarray(
        rs.rs2_deproject_pixel_to_point(intrinsics, list(pixel), 1.0), dtype=float
    )
    world_from_base = pose_rpy_to_matrix(base_in_world_rpy)
    base_from_camera = pose_rpy_to_matrix(flange_pose_rpy) @ np.asarray(
        cam2flange, dtype=float
    ).reshape(4, 4)
    world_from_camera = world_from_base @ base_from_camera
    origin = world_from_camera[:3, 3]
    ray_world = world_from_camera[:3, :3] @ ray_camera
    support_world = transform_point(world_from_base, np.asarray(plane_point_base, dtype=float))
    plane_z_world = float(support_world[2])
    if abs(float(ray_world[2])) < 1e-8:
        raise ValueError("相机视线与支撑平面近似平行，无法用 RGB 像素定位目标。")
    distance = (plane_z_world - float(origin[2])) / float(ray_world[2])
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("RGB 相机射线与支撑平面的交点位于相机后方或无效。")
    point_world = origin + distance * ray_world
    return transform_point(np.linalg.inv(world_from_base), point_world)


def correct_target_point_camera(
    point_camera: np.ndarray | list[float], radius_m: float | None = None
) -> np.ndarray:
    """将瓶身表面深度沿相机 Z 轴补偿到瓶身中心。

    ``radius_m`` 由分割掩码实测时优先使用；不传参数时保留旧的固定补偿行为。
    """
    point = np.asarray(point_camera, dtype=float).reshape(3).copy()
    point[2] += (
        float(radius_m)
        if radius_m is not None
        else config.TARGET_CENTER_DEPTH_OFFSET_M
    )
    return point


def mask_depth_point(
    depth_frame: Any, intrinsics: Any, mask_bool: np.ndarray
) -> tuple[np.ndarray | None, int, float, float | None]:
    """在分割掩码内取有效深度中位数并反投影掩码质心。

    返回 ``(point_camera, valid_count, valid_ratio, z_median)``。掩码有效像素
    不足或有效比例过低时返回空点，但保留计数和比例供界面显示。
    """
    mask = np.asarray(mask_bool, dtype=bool)
    width, height = depth_frame.get_width(), depth_frame.get_height()
    if mask.shape != (height, width):
        raise ValueError(
            f"分割掩码尺寸 {mask.shape} 与深度帧 {(height, width)} 不一致"
        )
    mask_area = int(np.count_nonzero(mask))
    if mask_area <= 0:
        return None, 0, 0.0, None
    depth_image = np.asanyarray(depth_frame.get_data(), dtype=np.float32)
    depth_m = depth_image * depth_frame.get_units()
    valid_mask = mask & (depth_m >= config.DEPTH_MIN_M) & (depth_m <= config.DEPTH_MAX_M)
    valid = depth_m[valid_mask]
    valid_count = int(valid.size)
    valid_ratio = float(valid_count / mask_area)
    if valid_count < 10 or valid_ratio < config.MASK_MIN_VALID_RATIO:
        return None, valid_count, valid_ratio, None
    z_median = float(np.median(valid))
    ys, xs = np.nonzero(mask)
    center_x = float(np.clip(np.mean(xs), 0, width - 1))
    center_y = float(np.clip(np.mean(ys), 0, height - 1))
    point = rs.rs2_deproject_pixel_to_point(
        intrinsics, [center_x, center_y], z_median
    )
    return np.asarray(point, dtype=float), valid_count, valid_ratio, z_median


def mask_radius_m(
    mask_bool: np.ndarray, z_m: float, intrinsics: Any
) -> float | None:
    """用掩码最小外接矩形短边和深度估算圆柱半径。"""
    mask = np.asarray(mask_bool, dtype=np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or not np.isfinite(z_m) or z_m <= 0:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3:
        return None
    (_cx, _cy), (width_px, height_px), _angle = cv2.minAreaRect(contour)
    short_px = min(float(width_px), float(height_px))
    fx = float(getattr(intrinsics, "fx", 0.0))
    if short_px <= 0 or fx <= 0:
        return None
    radius = short_px * float(z_m) / fx / 2.0
    if not (config.MEASURED_RADIUS_MIN_M <= radius <= config.MEASURED_RADIUS_MAX_M):
        return None
    return float(radius)


def mask_long_axis_camera(
    depth_frame: Any,
    intrinsics: Any,
    mask_bool: np.ndarray,
    z_m: float | None = None,
) -> np.ndarray | None:
    """用掩码最小外接矩形的长轴，反投影出物体的长轴方向（相机系单位向量）。

    躺倒的瓶子在图像里就是一条长条：取外接矩形长边的两个端点，用同一深度
    反投影成两个三维点，差向量就是瓶轴方向。**不需要任何姿态估计模型**。
    物体在图像里接近圆形（长宽比不够）时返回 None。
    """
    mask = np.asarray(mask_bool, dtype=np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3:
        return None
    box = cv2.boxPoints(cv2.minAreaRect(contour)).astype(float)
    edges = [float(np.linalg.norm(box[(index + 1) % 4] - box[index])) for index in range(4)]
    long_index = int(np.argmax(edges))
    short_length = float(min(edges))
    if short_length <= 1.0:
        return None
    if edges[long_index] / short_length < config.OBJECT_AXIS_MIN_ELONGATION:
        return None
    if z_m is None:
        depth_image = np.asanyarray(depth_frame.get_data(), dtype=np.float32)
        depth_m = depth_image * depth_frame.get_units()
        valid = depth_m[mask.astype(bool)]
        valid = valid[(valid >= config.DEPTH_MIN_M) & (valid <= config.DEPTH_MAX_M)]
        if valid.size < 10:
            return None
        z_m = float(np.median(valid))
    if not np.isfinite(z_m) or z_m <= 0:
        return None
    point_a = box[long_index]
    point_b = box[(long_index + 1) % 4]
    start = np.asarray(
        rs.rs2_deproject_pixel_to_point(
            intrinsics, [float(point_a[0]), float(point_a[1])], float(z_m)
        ),
        dtype=float,
    )
    end = np.asarray(
        rs.rs2_deproject_pixel_to_point(
            intrinsics, [float(point_b[0]), float(point_b[1])], float(z_m)
        ),
        dtype=float,
    )
    direction = end - start
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return None
    return direction / norm


def mask_principal_axis_camera(
    depth_frame: Any,
    intrinsics: Any,
    mask_bool: np.ndarray,
    *,
    max_points: int = 1600,
) -> np.ndarray | None:
    """从分割掩码内的 RGB-D 点云 PCA 估计物体三维主轴。"""
    mask = np.asarray(mask_bool, dtype=bool)
    depth_image = np.asanyarray(depth_frame.get_data(), dtype=np.float32)
    depth_m = depth_image * float(depth_frame.get_units())
    valid = mask & np.isfinite(depth_m)
    valid &= (depth_m >= config.DEPTH_MIN_M) & (depth_m <= config.DEPTH_MAX_M)
    pixels = np.argwhere(valid)
    if pixels.shape[0] < 30:
        return None
    if pixels.shape[0] > max_points:
        indices = np.linspace(0, pixels.shape[0] - 1, max_points).astype(int)
        pixels = pixels[indices]

    points = np.asarray(
        [
            rs.rs2_deproject_pixel_to_point(
                intrinsics,
                [float(col), float(row)],
                float(depth_m[row, col]),
            )
            for row, col in pixels
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(points)):
        points = points[np.all(np.isfinite(points), axis=1)]
    if points.shape[0] < 30:
        return None

    centered = points - np.median(points, axis=0)
    covariance = centered.T @ centered / max(points.shape[0] - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    largest = float(eigenvalues[-1])
    second = max(float(eigenvalues[-2]), 1e-12)
    elongation = float(np.sqrt(max(largest, 0.0) / second))
    if not np.isfinite(elongation) or elongation < config.OBJECT_AXIS_MIN_ELONGATION:
        return None
    axis = eigenvectors[:, -1]
    norm = float(np.linalg.norm(axis))
    return axis / norm if norm > 1e-9 else None


def bbox_radius_m(
    bbox: list[float] | tuple[float, ...], point_camera: np.ndarray, intrinsics: Any
) -> float | None:
    """在 bbox 回退模式下用框短边估算半径，便于日志对照。"""
    x1, y1, x2, y2 = [float(value) for value in bbox]
    short_px = min(abs(x2 - x1), abs(y2 - y1))
    fx = float(getattr(intrinsics, "fx", 0.0))
    z_m = float(np.asarray(point_camera, dtype=float).reshape(3)[2])
    if short_px <= 0 or fx <= 0 or not np.isfinite(z_m) or z_m <= 0:
        return None
    radius = short_px * z_m / fx / 2.0
    if not (config.MEASURED_RADIUS_MIN_M <= radius <= config.MEASURED_RADIUS_MAX_M):
        return None
    return float(radius)


def flange_pose_for_grasp(
    object_base: np.ndarray,
    current_flange_pose: np.ndarray,
    tool_offset: tuple[float, float, float] = config.GRIPPER_GRASP_OFFSET_TOOL_M,
) -> np.ndarray:
    """保持当前末端姿态，将 AG95 夹持中心放到目标点。"""
    current = np.asarray(current_flange_pose, dtype=float).reshape(6)
    rotation = sr3_rpy_to_rotation(current[3:])
    flange_position = np.asarray(object_base, dtype=float).reshape(3) - rotation @ np.asarray(
        tool_offset, dtype=float
    )
    return np.concatenate([flange_position, current[3:]])


def median_depth_point(
    depth_frame: Any,
    intrinsics: Any,
    bbox: list[float] | tuple[float, ...],
) -> tuple[np.ndarray | None, int]:
    """在检测框中心区域取有效深度中位数并反投影到相机坐标。"""
    x1, y1, x2, y2 = [int(value) for value in bbox]
    width, height = depth_frame.get_width(), depth_frame.get_height()
    x1, x2 = max(0, x1), min(width - 1, x2)
    y1, y2 = max(0, y1), min(height - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return None, 0
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    half_w = max(3, int((x2 - x1) * config.ROI_INSET / 2))
    half_h = max(3, int((y2 - y1) * config.ROI_INSET / 2))
    x1c, x2c = max(x1, center_x - half_w), min(x2, center_x + half_w)
    y1c, y2c = max(y1, center_y - half_h), min(y2, center_y + half_h)
    depth_image = np.asanyarray(depth_frame.get_data(), dtype=np.float32)
    depth_m = depth_image * depth_frame.get_units()
    roi = depth_m[y1c:y2c, x1c:x2c]
    valid = roi[(roi >= config.DEPTH_MIN_M) & (roi <= config.DEPTH_MAX_M)]
    if valid.size < config.MIN_DEPTH_VALID_PIXELS:
        return None, int(valid.size)
    # A bbox often contains background around a small cap. Use the nearest
    # dense depth cluster instead of allowing the background plane to dominate.
    histogram, edges = np.histogram(valid, bins=32, range=(config.DEPTH_MIN_M, config.DEPTH_MAX_M))
    peak = int(np.argmax(histogram))
    cluster = valid[(valid >= edges[peak]) & (valid <= edges[peak + 1])]
    z = float(np.median(cluster if cluster.size >= config.MIN_DEPTH_VALID_PIXELS else valid))
    point = rs.rs2_deproject_pixel_to_point(intrinsics, [center_x, center_y], z)
    return np.asarray(point, dtype=float), int(valid.size)
