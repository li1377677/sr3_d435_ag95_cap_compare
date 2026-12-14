# -*- coding: utf-8 -*-
"""SR3 放置点示教。

把机器人手动拖到 AG95 松开物体的位置后按回车，脚本只读取并保存位姿，
不会切换自动模式，也不会发送运动或夹爪指令。
"""

from __future__ import annotations

import json
import math
from datetime import datetime

import config
from sr3_robot import SR3Robot


def main() -> None:
    robot = SR3Robot()
    try:
        robot.connect()
        base_frame = robot.validate_base_frame()
        print(
            "SR3 基座坐标校验通过："
            f"A/B/C={[round(math.degrees(value), 2) for value in base_frame[3:]]} 度"
        )
        print("SR3 已连接。本脚本只读位姿，不会让机器人运动。")
        print("请在安全的手动/拖动模式下，把 AG95 移到放置物体的位置。")
        input("确认位置后按回车保存放置点：")
        pose = robot.get_pose_rpy()
        payload = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "frame": "SR3 flange in base",
            "base_frame_rpy_deg": list(config.BASE_FRAME_RPY_DEG),
            "unit": "m_rad",
            "pose_rpy": [float(value) for value in pose],
        }
        config.PLACE_POSE_PATH.parent.mkdir(parents=True, exist_ok=True)
        config.PLACE_POSE_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("放置点已保存：", config.PLACE_POSE_PATH)
        print("法兰位姿 [x, y, z, rx, ry, rz]：")
        print("  ", [round(float(value), 6) for value in pose])
    finally:
        robot.disconnect()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已取消放置点示教。")
    except Exception as exc:
        print(f"\n放置点示教失败：{type(exc).__name__}: {exc}")
        raise
