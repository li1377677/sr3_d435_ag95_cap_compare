# -*- coding: utf-8 -*-
"""只读示教：记录手动移动到的小盖子实际抓取位姿。"""
from __future__ import annotations
import json
from datetime import datetime
import numpy as np
import config
from sr3_robot import SR3Robot

def main() -> None:
    robot = SR3Robot()
    try:
        robot.connect()
        base = robot.validate_base_frame()
        print("SR3 已连接，基座姿态(度)：", np.round(np.degrees(base[3:]), 2).tolist())
        print("本程序只读取位姿，不发送运动或夹爪指令。")
        input("请在手动/拖动模式下把夹爪中心放到小盖子实际抓取点，确认后按回车：")
        pose = robot.get_pose_rpy()
        payload = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "frame": "SR3 flange in base",
            "unit": "m_rad",
            "base_frame_rpy_deg": list(config.BASE_FRAME_RPY_DEG),
            "pose_rpy": [float(x) for x in pose],
        }
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        config.TEACH_POSE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已保存实际抓取示教位姿：", config.TEACH_POSE_PATH)
        print("法兰 [x,y,z,rx,ry,rz] =", np.round(pose, 6).tolist())
    finally:
        robot.disconnect()

if __name__ == "__main__":
    main()
