# -*- coding: utf-8 -*-
"""SR3 + D435 眼在手上标定。

采集时手动拖动机器人，让棋盘出现在不同位置和姿态，按 S 保存样本，按 Q 结束。
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import config
from d435_camera import D435Camera
from sr3_robot import SR3Robot
from text_render import configure_display_window, draw_texts


WINDOW_TITLE = "SR3 D435 Hand-Eye Calibration"


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("sr3_handeye")


def detect_board(image: np.ndarray) -> tuple[bool, np.ndarray | None, np.ndarray]:
    """检测棋盘内角点，并返回带角点标注的图像。"""
    pattern = (config.CHESSBOARD_COLS, config.CHESSBOARD_ROWS)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(
        gray, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    )
    if found:
        annotated = image.copy()
        cv2.drawChessboardCorners(annotated, pattern, corners, found)
        return True, corners, annotated
    return False, None, image.copy()


def _object_points() -> np.ndarray:
    points = np.zeros(
        (config.CHESSBOARD_ROWS * config.CHESSBOARD_COLS, 3), dtype=np.float32
    )
    points[:, :2] = np.mgrid[
        0 : config.CHESSBOARD_COLS, 0 : config.CHESSBOARD_ROWS
    ].T.reshape(-1, 2)
    points *= config.CHESSBOARD_SQUARE_M
    return points


def _session_dir() -> Path:
    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = config.CALIBRATION_DIR / session
    (directory / "images" / "raw").mkdir(parents=True, exist_ok=True)
    (directory / "images" / "draw").mkdir(parents=True, exist_ok=True)
    return directory


def _save_pose(path: Path, pose: np.ndarray) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(",".join(f"{value:.12g}" for value in pose) + "\n")


def _motion_between(poses: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
    """返回两次四元数位姿之间的平移米数和旋转角度。"""
    before, after = poses
    translation = float(np.linalg.norm(after[:3] - before[:3]))
    angle = float(
        np.degrees(
            (
                Rotation.from_quat(before[3:]).inv()
                * Rotation.from_quat(after[3:])
            ).magnitude()
        )
    )
    return translation, angle


def _average_quaternion_pose(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Average nearby poses while handling q and -q as the same rotation."""
    before = np.asarray(before, dtype=float).reshape(7)
    after = np.asarray(after, dtype=float).reshape(7)
    q0, q1 = before[3:].copy(), after[3:].copy()
    n0, n1 = np.linalg.norm(q0), np.linalg.norm(q1)
    if min(n0, n1) < 1e-8:
        raise ValueError("采样位姿四元数无效")
    q0 /= n0
    q1 /= n1
    if float(q0 @ q1) < 0.0:
        q1 = -q1
    q = q0 + q1
    q /= np.linalg.norm(q)
    return np.r_[(before[:3] + after[:3]) / 2.0, q]


def _intrinsics_to_dict(intrinsics: Any) -> dict[str, Any]:
    """把 RealSense 当前彩色流内参保存为可复现的 JSON。"""
    if intrinsics is None:
        raise RuntimeError("相机尚未提供彩色流内参")
    return {
        "width": int(intrinsics.width),
        "height": int(intrinsics.height),
        "fx": float(intrinsics.fx),
        "fy": float(intrinsics.fy),
        "ppx": float(intrinsics.ppx),
        "ppy": float(intrinsics.ppy),
        "model": str(intrinsics.model),
        "coeffs": [float(value) for value in intrinsics.coeffs],
    }


def _validate_intrinsics_for_opencv(intrinsics: Any) -> None:
    """Reject unsupported nonzero RealSense distortion models instead of guessing."""
    model = str(intrinsics.model)
    coeffs = np.asarray(intrinsics.coeffs, dtype=float)
    LOGGER.info("彩色流：%sx%s，畸变模型=%s，coeffs=%s", intrinsics.width, intrinsics.height, model, coeffs.tolist())
    if not np.all(np.isfinite(coeffs)):
        raise RuntimeError("彩色流畸变系数包含非有限值")
    supported_forward_models = {
        "distortion.none",
        "distortion.brown_conrady",
        "none",
        "brown_conrady",
    }
    if np.any(np.abs(coeffs) > 1e-12) and model not in supported_forward_models:
        raise RuntimeError(f"彩色流畸变模型 {model} 含非零系数，不能直接传给 OpenCV solvePnP")


def _save_intrinsics(path: Path, intrinsics: Any) -> None:
    path.write_text(
        json.dumps(_intrinsics_to_dict(intrinsics), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _load_intrinsics(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """读取采样时保存的 RealSense 内参；旧会话没有该文件时返回 None。"""
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    required = ("width", "height", "fx", "fy", "ppx", "ppy", "coeffs")
    if any(key not in data for key in required):
        raise ValueError(f"相机内参文件字段不完整：{path}")
    matrix = np.array(
        [
            [data["fx"], 0.0, data["ppx"]],
            [0.0, data["fy"], data["ppy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    distortion = np.asarray(data["coeffs"], dtype=float).reshape(-1, 1)
    return matrix, distortion, data


def collect_samples(session_dir: Path) -> int:
    """采集棋盘图像和 SR3 法兰位姿。"""
    raw_dir = session_dir / "images" / "raw"
    draw_dir = session_dir / "images" / "draw"
    poses_path = session_dir / "poses.txt"
    robot = SR3Robot()
    camera = D435Camera()
    sample_count = 0
    last_pose: np.ndarray | None = None
    try:
        robot.connect()
        camera.start()
        configure_display_window(WINDOW_TITLE)
        intrinsics_path = session_dir / "realsense_intrinsics.json"
        intrinsics_saved = False
        print("\n手动拖动 SR3，让棋盘覆盖不同距离、位置和旋转姿态。")
        print(
            f"画面显示 BOARD OK 后按 S 采样，至少采集 {config.MIN_CALIBRATION_SAMPLES} "
            "个不同姿态；按 Q 结束。\n"
        )
        while True:
            color, _depth, _depth_view = camera.get_frames()
            if color is None:
                continue
            if not intrinsics_saved:
                _validate_intrinsics_for_opencv(camera.color_intrinsics)
                _save_intrinsics(intrinsics_path, camera.color_intrinsics)
                intrinsics_saved = True
                LOGGER.info("已保存 RealSense 彩色流内参：%s", intrinsics_path)
            found, _corners, annotated = detect_board(color)
            status = "棋盘已识别 - 按 S 保存" if found else "未检测到棋盘"
            color_text = (0, 220, 0) if found else (0, 0, 255)
            draw_texts(
                annotated,
                [
                    (
                        f"{status}   样本={sample_count}/{config.MIN_CALIBRATION_SAMPLES}",
                        (12, 8),
                        22,
                        color_text,
                        1,
                    )
                ],
            )
            cv2.imshow(WINDOW_TITLE, annotated)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key != ord("s") or not found:
                continue

            # 按键后的新图像才与按键时刻的机器人位姿配对，避免使用旧画面。
            pose_before = robot.get_pose_quaternion()
            capture, _capture_depth, _capture_depth_view = camera.get_frames()
            if capture is None:
                print("本次采样取图失败，已跳过。")
                continue
            capture_found, _capture_corners, capture_annotated = detect_board(capture)
            pose_after = robot.get_pose_quaternion()
            if not capture_found:
                print("本次采样未检测到棋盘，已跳过。")
                continue
            translation_change, angle_change = _motion_between((pose_before, pose_after))
            if translation_change > 0.001 or angle_change > 0.5:
                print(
                    "采样期间机器人仍在移动，已跳过："
                    f"平移 {translation_change * 1000:.1f} mm，旋转 {angle_change:.2f} 度。"
                )
                continue
            try:
                pose = _average_quaternion_pose(pose_before, pose_after)
            except ValueError as exc:
                print(f"{exc}，本次采样已跳过。")
                continue
            if last_pose is not None:
                translation_change = float(np.linalg.norm(pose[:3] - last_pose[:3]))
                angle_change = float(
                    np.degrees(
                        (Rotation.from_quat(last_pose[3:]).inv()
                         * Rotation.from_quat(pose[3:])).magnitude()
                    )
                )
                if translation_change < 0.015 and angle_change < 5.0:
                    print("与上一个姿态变化太小，请换一个明显不同的姿态。")
                    continue

            raw_path = raw_dir / f"{sample_count:04d}.png"
            draw_path = draw_dir / f"{sample_count:04d}.png"
            if not cv2.imwrite(str(raw_path), capture):
                raise RuntimeError(f"无法保存标定图像：{raw_path}")
            if not cv2.imwrite(str(draw_path), capture_annotated):
                raise RuntimeError(f"无法保存标定预览：{draw_path}")
            _save_pose(poses_path, pose)
            last_pose = pose
            sample_count += 1
            print(f"已保存第 {sample_count} 个样本：{raw_path.name}")
    finally:
        cv2.destroyAllWindows()
        camera.stop()
        robot.disconnect()
    return sample_count


def _load_samples(session_dir: Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    poses_path = session_dir / "poses.txt"
    raw_dir = session_dir / "images" / "raw"
    if not poses_path.is_file():
        raise FileNotFoundError(f"没有找到位姿文件：{poses_path}")
    poses = []
    for line in poses_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            values = np.asarray([float(value) for value in line.split(",")])
            if values.shape != (7,):
                raise ValueError(f"位姿行必须有 7 个数：{line}")
            poses.append(values)
    image_paths = sorted(
        [*raw_dir.glob("*.png"), *raw_dir.glob("*.jpg"), *raw_dir.glob("*.jpeg")]
    )
    if len(poses) != len(image_paths):
        raise RuntimeError(f"图像数量 {len(image_paths)} 与位姿数量 {len(poses)} 不一致")
    return poses, [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in image_paths]


def _pose_rotation(pose: np.ndarray) -> np.ndarray:
    """从保存的 [x,y,z,qx,qy,qz,qw] 得到法兰旋转矩阵。

    xCoreSDK 的 postureToTransArray 已确认使用 [rx, ry, rz] 的 xyz 约定。
    """
    quaternion = np.asarray(pose[3:], dtype=float).reshape(4)
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-8 or not np.all(np.isfinite(quaternion)):
        raise ValueError("位姿中的四元数无效")
    return Rotation.from_quat(quaternion / norm).as_matrix()


def _build_base_to_flange(poses: list[np.ndarray]) -> list[np.ndarray]:
    """将机器人位姿列表转换成 T_base_flange 齐次矩阵。"""
    transforms = []
    for pose in poses:
        position = np.asarray(pose[:3], dtype=float).reshape(3)
        if not np.all(np.isfinite(position)):
            raise ValueError("位姿中的法兰位置无效")
        transforms.append(
            np.block([
                [_pose_rotation(pose), position[:, None]],
                [np.zeros((1, 3)), np.ones((1, 1))],
            ])
        )
    return transforms


def _validate_rotation_matrix(rotation: np.ndarray, name: str) -> np.ndarray:
    """检查旋转矩阵是否为有限的右手正交矩阵。"""
    matrix = np.asarray(rotation, dtype=float)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} 不是有限的 3x3 矩阵")
    determinant = float(np.linalg.det(matrix))
    if determinant <= 1e-6:
        raise ValueError(
            f"{name} 的行列式为 {determinant:.6g}，不是右手旋转矩阵"
        )
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-4):
        raise ValueError(f"{name} 不满足正交矩阵约束")
    return matrix


def _evaluate(
    base_flange: list[np.ndarray], camera_target: list[np.ndarray], flange_camera: np.ndarray
) -> tuple[float, float]:
    target_base = [base @ flange_camera @ target for base, target in zip(base_flange, camera_target)]
    for index, transform in enumerate(target_base):
        _validate_rotation_matrix(transform[:3, :3], f"第 {index} 个目标基座旋转")
    positions = np.asarray([transform[:3, 3] for transform in target_base])
    center = positions.mean(axis=0)
    position_rms = float(np.sqrt(np.mean(np.sum((positions - center) ** 2, axis=1))))
    rotations = Rotation.from_matrix(np.asarray([transform[:3, :3] for transform in target_base]))
    mean_rotation = rotations.mean()
    rotation_errors = np.degrees((mean_rotation.inv() * rotations).magnitude())
    rotation_rms = float(np.sqrt(np.mean(rotation_errors**2)))
    return position_rms, rotation_rms


def _solve_handeye_methods(
    base_to_flange: list[np.ndarray],
    target_to_camera: list[np.ndarray],
) -> list[dict[str, Any]]:
    """运行多个 OpenCV 手眼算法，并过滤掉无效结果。"""
    rotations_flange = [transform[:3, :3] for transform in base_to_flange]
    translations_flange = [transform[:3, 3] for transform in base_to_flange]
    rotations_target = [transform[:3, :3] for transform in target_to_camera]
    translations_target = [transform[:3, 3] for transform in target_to_camera]
    methods = {
        "Tsai": cv2.CALIB_HAND_EYE_TSAI,
        "Park": cv2.CALIB_HAND_EYE_PARK,
        "Horaud": cv2.CALIB_HAND_EYE_HORAUD,
        "Andreff": cv2.CALIB_HAND_EYE_ANDREFF,
        "Daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }
    candidates: list[dict[str, Any]] = []
    for name, method in methods.items():
        try:
            rotation, translation = cv2.calibrateHandEye(
                rotations_flange,
                translations_flange,
                rotations_target,
                translations_target,
                method=method,
            )
            rotation = _validate_rotation_matrix(rotation, f"{name} 输出旋转")
            flange_camera = np.block([
                [rotation, np.asarray(translation).reshape(3, 1)],
                [np.zeros((1, 3)), np.ones((1, 1))],
            ])
            position_rms, rotation_rms = _evaluate(
                base_to_flange, target_to_camera, flange_camera
            )
            translation_norm = float(np.linalg.norm(translation))
            LOGGER.info(
                "%s：相机到法兰距离 %.3f m，位置 RMS %.2f mm，旋转 RMS %.2f 度",
                name,
                translation_norm,
                position_rms * 1000,
                rotation_rms,
            )
            candidates.append({
                "method": name,
                "transform": flange_camera,
                "position_rms": position_rms,
                "rotation_rms_deg": rotation_rms,
                "translation_norm": translation_norm,
            })
        except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
            LOGGER.warning("%s 求解结果无效，已跳过：%s", name, exc)
    return candidates


def solve_calibration(session_dir: Path) -> Path:
    poses, images = _load_samples(session_dir)
    if len(poses) < config.MIN_CALIBRATION_SAMPLES:
        raise RuntimeError(
            f"当前只有 {len(poses)} 个样本，至少需要 {config.MIN_CALIBRATION_SAMPLES} 个。"
        )
    object_points_template = _object_points()
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    valid_poses: list[np.ndarray] = []
    image_size = None
    for index, (pose, image) in enumerate(zip(poses, images)):
        if image is None:
            continue
        found, corners, _ = detect_board(image)
        if not found or corners is None:
            LOGGER.warning("第 %d 张图没有检测到棋盘，跳过", index)
            continue
        if image_size is None:
            image_size = (image.shape[1], image.shape[0])
        object_points.append(object_points_template.copy())
        image_points.append(np.asarray(corners, dtype=np.float32))
        valid_poses.append(pose)
    if len(valid_poses) < config.MIN_CALIBRATION_SAMPLES:
        raise RuntimeError(f"有效棋盘样本只有 {len(valid_poses)} 个，数量不足。")

    # 自标定内参只用于旧会话兼容；新会话优先使用采样时保存的 RealSense 内参。
    estimated_rms, estimated_camera_matrix, estimated_distortion, estimated_rvecs, estimated_tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    LOGGER.info("自标定相机重投影 RMS：%.4f 像素", estimated_rms)
    intrinsics = _load_intrinsics(session_dir / "realsense_intrinsics.json")
    if intrinsics is None:
        LOGGER.warning(
            "当前会话没有 RealSense 内参文件，将使用自标定内参；建议重新采集会话。"
        )
        camera_matrix = estimated_camera_matrix
        distortion = estimated_distortion
        pose_rms = list(zip(estimated_rvecs, estimated_tvecs))
        intrinsics_source = "calibrateCamera 自估"
        camera_rms = float(estimated_rms)
    else:
        camera_matrix, distortion, intrinsics_data = intrinsics
        if (int(intrinsics_data["width"]), int(intrinsics_data["height"])) != image_size:
            raise RuntimeError(
                "采样内参与图像分辨率不一致："
                f"{intrinsics_data['width']}x{intrinsics_data['height']} "
                f"vs {image_size[0]}x{image_size[1]}"
            )
        pose_rms = []
        reprojection_errors = []
        for points in image_points:
            ok, rvec, tvec = cv2.solvePnP(
                object_points_template,
                points,
                camera_matrix,
                distortion,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                raise RuntimeError("RealSense 内参下棋盘 solvePnP 失败")
            pose_rms.append((rvec, tvec))
            projected, _ = cv2.projectPoints(
                object_points_template, rvec, tvec, camera_matrix, distortion
            )
            reprojection_errors.append(
                float(
                    np.sqrt(
                        np.mean(
                            np.sum(
                                (projected.reshape(-1, 2) - points.reshape(-1, 2)) ** 2,
                                axis=1,
                            )
                        )
                    )
                )
            )
        camera_rms = float(np.sqrt(np.mean(np.square(reprojection_errors))))
        intrinsics_source = "RealSense 采样内参"
    target_to_camera = []
    for rvec, tvec in pose_rms:
        target_to_camera.append(np.block([
            [cv2.Rodrigues(rvec)[0], np.asarray(tvec).reshape(3, 1)],
            [np.zeros((1, 3)), np.ones((1, 1))],
        ]))

    base_to_flange = _build_base_to_flange(valid_poses)
    LOGGER.info("使用当前 SR3 SDK xyz 姿态约定计算手眼标定")
    candidates = _solve_handeye_methods(base_to_flange, target_to_camera)
    if not candidates:
        raise RuntimeError(
            "当前 SR3 SDK 姿态约定没有得到有效手眼标定结果；"
            "请确认棋盘固定不动，并重新采集更丰富的姿态。"
        )
    accepted = [
        item for item in candidates
        if item["position_rms"] <= config.HAND_EYE_POSITION_RMS_TOLERANCE_M
        and item["rotation_rms_deg"] <= config.HAND_EYE_ROTATION_RMS_TOLERANCE_DEG
    ]
    if not accepted:
        summary = "; ".join(
            f"{item['method']}: {item['position_rms']*1000:.1f} mm/{item['rotation_rms_deg']:.2f} deg"
            for item in candidates
        )
        raise RuntimeError(
            "所有手眼算法均未达到质量门槛："
            f"{summary}；"
            "请固定标定板并重新采集至少 20 个姿态。"
        )
    accepted.sort(key=lambda item: (item["position_rms"], item["rotation_rms_deg"]))
    best = accepted[0]

    config.CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    np.save(config.CAM2FLANGE_PATH, best["transform"])
    storage = cv2.FileStorage(str(config.CAMERA_INTRINSICS_PATH), cv2.FILE_STORAGE_WRITE)
    storage.write("image_width", int(image_size[0]))
    storage.write("image_height", int(image_size[1]))
    storage.write("camera_matrix", camera_matrix)
    storage.write("distortion_coefficients", distortion)
    storage.release()
    report = {
        "session_dir": str(session_dir),
        "method": best["method"],
        "camera_rms_px": float(camera_rms),
        "position_rms_m": best["position_rms"],
        "rotation_rms_deg": best["rotation_rms_deg"],
        "pose_rotation_mode": "SR3 SDK xyz（rx, ry, rz）",
        "intrinsics_source": intrinsics_source,
        "chessboard_square_m": config.CHESSBOARD_SQUARE_M,
        "cam2flange": best["transform"].tolist(),
        "candidates": [
            {
                "method": item["method"],
                "position_rms_m": item["position_rms"],
                "rotation_rms_deg": item["rotation_rms_deg"],
                "translation_norm_m": item["translation_norm"],
                "accepted": item in accepted,
            }
            for item in candidates
        ],
    }
    (config.CALIBRATION_DIR / "calibration_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n标定完成，已保存：{config.CAM2FLANGE_PATH}")
    print(f"方法={best['method']}，位置 RMS={best['position_rms']*1000:.2f} mm，旋转 RMS={best['rotation_rms_deg']:.2f} 度")
    return config.CAM2FLANGE_PATH


def main() -> None:
    session_dir = _session_dir()
    print(f"本次标定数据目录：{session_dir}")
    count = collect_samples(session_dir)
    if count < config.MIN_CALIBRATION_SAMPLES:
        raise RuntimeError(
            f"只采集到 {count} 个样本；至少需要 {config.MIN_CALIBRATION_SAMPLES} 个。"
        )
    solve_calibration(session_dir)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已取消标定。")
    except Exception as exc:
        print(f"\n标定失败：{type(exc).__name__}: {exc}")
        raise
