# -*- coding: utf-8 -*-
"""Start -> detect -> vertical pick -> taught place -> start, until stopped."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import time

import cv2
import numpy as np

import config
from ag95_gripper import AG95Gripper
from cap_vision import detect_caps, draw_caps, load_cap_detector
from d435_camera import D435Camera
from geometry import camera_point_to_base, correct_target_point_camera, load_cam2flange
from grasp_cycle import execute_cycle, load_place_pose, plan_cycle, tool_center
from sr3_robot import SR3Robot
from text_render import configure_display_window, draw_texts

WINDOW = "SR3 Cap Automatic Grasp"


class StopRequested(KeyboardInterrupt):
    pass


class StableCap:
    def __init__(self):
        self.points = []

    def update(self, candidate):
        if candidate is None:
            self.points.clear()
            return False
        point = np.asarray(candidate["point_camera"], dtype=float)
        if self.points and np.linalg.norm(point-self.points[-1]) > config.AUTO_GRASP_STABILITY_M:
            self.points.clear()
        self.points.append(point.copy())
        self.points = self.points[-config.AUTO_GRASP_STABLE_FRAMES:]
        return len(self.points) == config.AUTO_GRASP_STABLE_FRAMES and max(
            np.linalg.norm(p-np.mean(self.points, axis=0)) for p in self.points
        ) <= config.AUTO_GRASP_STABILITY_M


def eligible_caps(candidates, observation_pose, cam2flange, place_pose):
    place_center = tool_center(place_pose)
    result = []
    for item in candidates:
        if item["point_camera"] is None:
            continue
        point_base = camera_point_to_base(correct_target_point_camera(item["point_camera"]), observation_pose, cam2flange)
        if np.linalg.norm(point_base-place_center) > config.AUTO_PLACE_EXCLUSION_M:
            result.append(item)
    return result


def append_log(payload):
    config.AUTO_GRASP_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with config.AUTO_GRASP_LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False,
                                default=lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value)) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Detect and plan without robot/gripper actions")
    args = parser.parse_args()
    motion = config.AUTO_GRASP_MOTION and not args.preview
    print(
        f"速度倍率={config.MOTION_SPEED_SCALE:g}，转场={config.LINEAR_SPEED_MM_S} mm/s，"
        f"抓取下降/抬升={config.AUTO_APPROACH_SPEED_MM_S}/{config.AUTO_LIFT_SPEED_MM_S} mm/s，"
        f"放置下降/抬升={config.AUTO_PLACE_SPEED_MM_S}/{config.AUTO_PLACE_LIFT_SPEED_MM_S} mm/s，"
        f"抓取接近/抬升高度={config.AUTO_GRASP_APPROACH_M*1000:.0f}/{config.AUTO_GRASP_LIFT_M*1000:.0f} mm，"
        f"放置接近/抬升高度={config.AUTO_PLACE_APPROACH_M*1000:.0f}/{config.AUTO_PLACE_LIFT_M*1000:.0f} mm，"
        f"回位={config.LINEAR_SPEED_MM_S} mm/s"
        + (f" (jointSpeed {config.JOINT_SPEED_PERCENT}%)，" if config.MOVEJ_USE_JOINT_SPEED else " (speed 模式)，")
        + f"竖直抓取补偿={config.GRASP_VERTICAL_COMPENSATION_MM:+.1f} mm（正值抓深）"
        + f"，夹爪轴向补偿 X/Y={config.GRASP_HORIZONTAL_X_COMPENSATION_MM:+.1f}/"
        + f"{config.GRASP_HORIZONTAL_Y_COMPENSATION_MM:+.1f} mm"
        + f"，绕工具 Z 轴旋转={config.GRASP_TOOL_Z_ROTATION_DEG:+.1f} 度"
    )
    cam2flange = load_cam2flange()
    place_pose = load_place_pose()
    model = load_cap_detector()
    robot, camera = SR3Robot(), D435Camera()
    completed = 0
    last_preview = 0.0

    def checkpoint():
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            raise StopRequested
        # Ctrl+C still works when the terminal has focus.
        import msvcrt
        if msvcrt.kbhit() and msvcrt.getwch() in ("q", "Q", "\x1b", "\x03"):
            raise StopRequested

    def pump():
        checkpoint()
        color, _, _ = camera.get_frames()
        if color is not None:
            draw_texts(color, [(f"{robot.status_text} | 已完成 {completed}", (12, 8), 22, (0, 220, 255), 1)])
            cv2.imshow(WINDOW, color)
        checkpoint()

    try:
        robot.connect()
        robot.validate_base_frame()
        # Keep both: camera geometry uses flange pose, exact return uses joints.
        start_joints = robot.get_joints()
        start_pose = robot.get_pose_rpy().copy()
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        (config.DATA_DIR / "auto_start_pose.json").write_text(json.dumps({
            "timestamp": datetime.now().isoformat(timespec="seconds"), "unit": "m_rad",
            "pose_rpy": start_pose.tolist(), "joints_rad": start_joints,
        }, indent=2), encoding="utf-8")
        print("已记录起始观察位姿：", start_pose.tolist())
        print("已记录起始关节角：", start_joints)
        print("自动抓放循环，Q / Esc / Ctrl+C 停止。" if motion else "预览：不发送运动或夹爪指令。")
        camera.start()
        configure_display_window(WINDOW)
        cv2.imshow(WINDOW, np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), dtype=np.uint8))
        checkpoint()
        robot.pump_callback = pump
        if motion:
            # Only the automatic entrypoint changes this process's operation mode.
            config.OPERATE_MODE = "automatic"
            robot.prepare_motion()
            gripper = AG95Gripper(robot)
            gripper.pump_callback = pump
            state = gripper.read_state()
            if state["init_state"] != 1:
                gripper.initialize(full_calibration=False)
        tracker = StableCap()
        while True:
            checkpoint()
            color, depth, _ = camera.get_frames()
            if color is None or depth is None:
                continue
            candidates = detect_caps(model, color, depth, camera.aligned_depth_intrinsics)
            choices = eligible_caps(candidates, start_pose, cam2flange, place_pose)
            candidate = choices[0] if choices else None
            canvas = draw_caps(color, candidates)
            draw_texts(canvas, [(f"已完成 {completed}", (12, 8), 22, (0, 220, 255), 1)])
            cv2.imshow(WINDOW, canvas)
            checkpoint()
            if not tracker.update(candidate):
                continue
            # Pair a fresh exposure with robot readings, then check that target
            # and observation pose still agree with the stability window.
            before = robot.get_pose_rpy()
            fresh_color, fresh_depth, _ = camera.get_frames()
            after = robot.get_pose_rpy()
            if fresh_color is None or fresh_depth is None:
                tracker.points.clear()
                continue
            if robot._pose_error(before, after)[0] > .001 or robot._pose_error(before, after)[1] > .5:
                tracker.points.clear()
                continue
            position_error, angle_error = robot._pose_error(after, start_pose)
            if position_error > config.POSE_POSITION_TOLERANCE_M or angle_error > config.POSE_ROTATION_TOLERANCE_DEG:
                raise RuntimeError("机械臂离开起始观察位姿，请重新启动以记录新起点。")
            fresh = eligible_caps(detect_caps(model, fresh_color, fresh_depth, camera.aligned_depth_intrinsics),
                                  after, cam2flange, place_pose)
            fresh = [item for item in fresh if np.linalg.norm(item["point_camera"]-candidate["point_camera"]) <= config.AUTO_GRASP_STABILITY_M]
            if not fresh:
                tracker.points.clear()
                continue
            plan = plan_cycle(robot, fresh[0]["point_camera"], after, cam2flange, place_pose)
            if not motion:
                if time.monotonic()-last_preview > 2:
                    print("预览抓取位姿：", plan["grasp"].tolist())
                    last_preview = time.monotonic()
                continue
            payload = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                       "plan": plan, "candidate": fresh[0], "start_pose": start_pose,
                       "vertical_compensation_mm": config.GRASP_VERTICAL_COMPENSATION_MM,
                       "horizontal_x_compensation_mm": config.GRASP_HORIZONTAL_X_COMPENSATION_MM,
                       "horizontal_y_compensation_mm": config.GRASP_HORIZONTAL_Y_COMPENSATION_MM,
                       "result": "failure"}
            try:
                payload["gripper"] = execute_cycle(robot, gripper, plan, start_joints, checkpoint)
                payload["result"] = "cycle_completed"
                completed += 1
                print(f"第 {completed} 轮抓放完成，已回起点，等待下一个盖子。")
            except BaseException as exc:
                payload["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                append_log(payload)
            tracker.points.clear()
            # Flush frames from the transfer and wait for exposure/depth settling.
            deadline = time.monotonic()+config.AUTO_RETURN_SETTLE_S
            while time.monotonic() < deadline:
                pump()
    finally:
        robot.pump_callback = None
        if motion and robot.robot is not None:
            try:
                ec = {}
                robot.robot.stop(ec)
                if ec.get("ec", 0):
                    print("控制器停止反馈：", ec)
            except Exception as exc:
                print("发送停止指令失败：", exc)
        camera.stop()
        cv2.destroyAllWindows()
        robot.disconnect()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已停止自动循环，夹爪保持当前状态。")
    except Exception as exc:
        print(f"自动循环已停止：{type(exc).__name__}: {exc}")
        raise
