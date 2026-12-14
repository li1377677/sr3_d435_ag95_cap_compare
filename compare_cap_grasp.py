# -*- coding: utf-8 -*-
"""拍照计算小盖子垂直抓取位姿，并与人工示教位姿比较。

流程：把相机移到能看见盖子的观察位姿，窗口中按 Enter/S 拍照；随后手动把
机械臂移到真实抓取点并回车读取。程序只读机器人和相机状态，
不发送运动、夹爪或自动抓取指令。
"""
from __future__ import annotations
import json
from datetime import datetime
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import config
from d435_camera import D435Camera
from geometry import configured_grasp_rpy, flange_pose_for_grasp, load_cam2flange, pose_rpy_to_matrix
from cap_vision import detect_target as _detect, load_cap_detector
from grasp_cycle import grasp_target_base
from sr3_robot import SR3Robot
from text_render import configure_display_window, draw_texts

WINDOW_TITLE = "SR3 D435 Cap Vertical Grasp Compare"

def _rotation_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees((Rotation.from_euler("xyz", a[3:]).inv() * Rotation.from_euler("xyz", b[3:])).magnitude()))

def _capture(camera, model, robot):
    configure_display_window(WINDOW_TITLE)
    print("窗口中按 Enter/S 拍照计算，按 Q 退出。")
    while True:
        color, depth, _ = camera.get_frames()
        if color is None or depth is None:
            continue
        candidate, canvas = _detect(model, color, depth, camera.aligned_depth_intrinsics)
        draw_texts(canvas, [("确认看到同一个小盖子后按 Enter/S；Q 退出", (12, 30), 20, (255, 220, 0), 1)])
        cv2.imshow(WINDOW_TITLE, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            raise KeyboardInterrupt
        if key not in (10, 13, ord("s")):
            continue
        before = robot.get_pose_rpy()
        capture_color, capture_depth, _ = camera.get_frames()
        after = robot.get_pose_rpy()
        if capture_color is None or capture_depth is None:
            continue
        candidate, _ = _detect(model, capture_color, capture_depth, camera.aligned_depth_intrinsics)
        if candidate is None or candidate["point_camera"] is None:
            print("本帧没有有效盖子深度，请调整目标/相机后重试。")
            continue
        if np.linalg.norm(after[:3] - before[:3]) > 0.001 or _rotation_error(before, after) > 0.5:
            print("采照期间机械臂仍在移动，已丢弃本帧。")
            continue
        middle_rotation = Rotation.from_quat([
            Rotation.from_euler("xyz", before[3:]).as_quat(),
            Rotation.from_euler("xyz", after[3:]).as_quat(),
        ]).mean()
        middle = np.r_[(before[:3] + after[:3]) / 2.0, middle_rotation.as_euler("xyz")]
        return candidate, middle, capture_color, capture_depth

def main() -> None:
    cam2flange = load_cam2flange()
    model = load_cap_detector()
    camera, robot = D435Camera(), SR3Robot()
    try:
        robot.connect()
        robot.validate_base_frame()
        camera.start()
        candidate, observation_pose, color, depth = _capture(camera, model, robot)
        raw = np.asarray(candidate["point_camera"], dtype=float)
        object_base = grasp_target_base(raw, observation_pose, cam2flange, robot.validate_base_frame())
        print(f"世界竖直抓取补偿：{config.GRASP_VERTICAL_COMPENSATION_MM:+.1f} mm（正值抓深）")
        print("夹爪方向补偿 X/Y："
              f"{config.GRASP_HORIZONTAL_X_COMPENSATION_MM:+.1f}/"
              f"{config.GRASP_HORIZONTAL_Y_COMPENSATION_MM:+.1f} mm")
        vertical_reference = observation_pose.copy()
        vertical_reference[3:] = configured_grasp_rpy()
        visual_pose = flange_pose_for_grasp(object_base, vertical_reference)
        session = config.DATA_DIR / "comparisons" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        session.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(session / "color.png"), color)
        np.save(session / "depth_m.npy", np.asanyarray(depth.get_data()) * depth.get_units())
        prediction = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "frame": "SR3 flange in base", "unit": "m_rad",
            "camera_serial": camera.actual_serial,
            "candidate": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in candidate.items()},
            "observation_pose": observation_pose.tolist(),
            "visual_pose": visual_pose.tolist(), "object_base": object_base.tolist(),
            "cam2flange": cam2flange.tolist(),
            "tool_offset_m": list(config.GRIPPER_GRASP_OFFSET_TOOL_M),
            "depth_offset_m": config.TARGET_CENTER_DEPTH_OFFSET_M,
            "vertical_compensation_mm": config.GRASP_VERTICAL_COMPENSATION_MM,
            "horizontal_x_compensation_mm": config.GRASP_HORIZONTAL_X_COMPENSATION_MM,
            "horizontal_y_compensation_mm": config.GRASP_HORIZONTAL_Y_COMPENSATION_MM,
        }
        (session / "prediction.json").write_text(json.dumps(prediction, ensure_ascii=False, indent=2), encoding="utf-8")
        cv2.destroyAllWindows()
        camera.stop()
        print("\n已完成拍照和垂直抓取位姿计算。")
        print("视觉垂直抓取位姿：", np.round(visual_pose, 6).tolist())
        input("请在手动/拖动模式下把机械臂移到小盖子实际抓取点，确认后按回车读取：")
        truth = robot.get_pose_rpy().copy()
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        config.TEACH_POSE_PATH.write_text(json.dumps({"created_at": datetime.now().isoformat(timespec="seconds"), "frame": "SR3 flange in base", "unit": "m_rad", "pose_rpy": truth.tolist()}, ensure_ascii=False, indent=2), encoding="utf-8")
        center_truth = pose_rpy_to_matrix(truth)[:3, 3] + pose_rpy_to_matrix(truth)[:3, :3] @ np.asarray(config.GRIPPER_GRASP_OFFSET_TOOL_M)
        center_error = float(np.linalg.norm(object_base - center_truth))
        delta_mm = (object_base - center_truth) * 1000.0
        flange_error = float(np.linalg.norm(visual_pose[:3] - truth[:3]))
        rot_error = _rotation_error(truth, visual_pose)
        print("\n--- 小盖子垂直抓取对比 ---")
        print("检测类别/置信度：", candidate["name"], f"{candidate['confidence']:.3f}")
        print("目标基座坐标(m)：", np.round(object_base, 6).tolist())
        print("视觉垂直抓取位姿：", np.round(visual_pose, 6).tolist())
        print(f"夹持中心误差：{center_error*1000:.1f} mm")
        print(f"法兰位置误差：{flange_error*1000:.1f} mm")
        print(f"姿态误差：{rot_error:.1f} deg")
        print("基座系 XYZ 偏差(视觉减实际，mm)：", np.round(delta_mm, 2).tolist())
        passed = center_error <= config.VERIFY_CENTER_TOLERANCE_M
        print("结论：中心误差通过。" if passed else "结论：中心误差未通过，请重新标定/检查工具偏移。")
        payload = {"timestamp": datetime.now().isoformat(timespec="seconds"), "candidate": candidate, "observation_pose": observation_pose.tolist(), "truth_pose": truth.tolist(), "visual_pose": visual_pose.tolist(), "object_base": object_base.tolist(), "center_error_m": center_error, "flange_error_m": flange_error, "rotation_error_deg": rot_error, "passed": passed}
        payload["center_delta_xyz_mm"] = delta_mm.tolist()
        payload["session_dir"] = str(session)
        payload["vertical_compensation_mm"] = config.GRASP_VERTICAL_COMPENSATION_MM
        payload["horizontal_x_compensation_mm"] = config.GRASP_HORIZONTAL_X_COMPENSATION_MM
        payload["horizontal_y_compensation_mm"] = config.GRASP_HORIZONTAL_Y_COMPENSATION_MM
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        with config.COMPARE_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")
    finally:
        cv2.destroyAllWindows()
        camera.stop()
        robot.disconnect()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已退出，未发送机械臂或夹爪动作。")
