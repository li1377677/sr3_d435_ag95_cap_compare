# -*- coding: utf-8 -*-
"""Intel RealSense D435 彩色/深度对齐取流。"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pyrealsense2 as rs

import config


class D435Camera:
    """提供彩色图、对齐深度帧和对应的彩色坐标系内参。"""

    def __init__(self) -> None:
        self.serial = config.CAMERA_SERIAL
        self.actual_serial: str | None = None
        self.pipeline: rs.pipeline | None = None
        self.align = rs.align(rs.stream.color)
        self.color_intrinsics: Any = None
        self.raw_depth_intrinsics: Any = None
        self.aligned_depth_intrinsics: Any = None
        # Backwards-compatible alias used by older callers: aligned depth profile.
        self.depth_intrinsics: Any = None

    def start(self) -> None:
        if self.pipeline is not None:
            return
        pipeline = rs.pipeline()
        stream_config = rs.config()
        stream_config.enable_device(self.serial)
        stream_config.enable_stream(
            rs.stream.color,
            config.CAMERA_WIDTH,
            config.CAMERA_HEIGHT,
            rs.format.bgr8,
            config.CAMERA_FPS,
        )
        stream_config.enable_stream(
            rs.stream.depth,
            config.CAMERA_WIDTH,
            config.CAMERA_HEIGHT,
            rs.format.z16,
            config.CAMERA_FPS,
        )
        try:
            profile = pipeline.start(stream_config)
            actual_serial = profile.get_device().get_info(rs.camera_info.serial_number)
            if actual_serial != self.serial:
                raise RuntimeError(
                    f"RealSense 设备绑定异常：要求序列号 {self.serial}，"
                    f"实际打开 {actual_serial}"
                )
            color_sensor = profile.get_device().first_color_sensor()
            if config.CAMERA_AUTO_EXPOSURE:
                if color_sensor.supports(rs.option.enable_auto_exposure):
                    color_sensor.set_option(rs.option.enable_auto_exposure, 1)
            elif color_sensor.supports(rs.option.exposure):
                color_sensor.set_option(rs.option.enable_auto_exposure, 0)
                color_sensor.set_option(rs.option.exposure, config.CAMERA_EXPOSURE)

            # Require ten good warm-up frames. A transient USB/startup timeout
            # may be retried, but repeated timeouts fail startup explicitly.
            warmed = 0
            consecutive_timeouts = 0
            last_timeout = None
            while warmed < 10:
                try:
                    pipeline.wait_for_frames(timeout_ms=3000)
                    warmed += 1
                    consecutive_timeouts = 0
                except RuntimeError as exc:
                    last_timeout = exc
                    consecutive_timeouts += 1
                    if consecutive_timeouts >= 3:
                        raise RuntimeError(
                            f"D435 已启动但连续 {consecutive_timeouts} 次未收到帧；"
                            f"序列号={actual_serial}，流={config.CAMERA_WIDTH}x"
                            f"{config.CAMERA_HEIGHT}@{config.CAMERA_FPS}，"
                            f"最后错误：{last_timeout}。请检查 USB 连接/带宽及相机占用。"
                        ) from exc
                    print(
                        f"D435 启动预热取帧超时（{consecutive_timeouts}/3），"
                        "正在重试。",
                        flush=True,
                    )

            self.pipeline = pipeline
            self.actual_serial = actual_serial
            color_profile = profile.get_stream(rs.stream.color)
            depth_profile = profile.get_stream(rs.stream.depth)
            self.color_intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
            self.raw_depth_intrinsics = depth_profile.as_video_stream_profile().get_intrinsics()
            self.aligned_depth_intrinsics = self.color_intrinsics
            self.depth_intrinsics = self.aligned_depth_intrinsics
            for label, stream in (("彩色", color_profile), ("深度", depth_profile)):
                video = stream.as_video_stream_profile()
                print(f"D435 {label}：{video.width()}x{video.height()} @{stream.fps()} FPS，{stream.format()}")
        except Exception:
            # Never leave a half-started pipeline consuming the camera/USB stream.
            try:
                pipeline.stop()
            except Exception:
                pass
            self.pipeline = None
            self.actual_serial = None
            self.color_intrinsics = None
            self.raw_depth_intrinsics = None
            self.aligned_depth_intrinsics = None
            self.depth_intrinsics = None
            raise

    def get_frames(self) -> tuple[np.ndarray | None, Any, np.ndarray | None]:
        if self.pipeline is None:
            raise RuntimeError("D435 尚未启动")
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=3000)
            aligned = self.align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                return None, None, None
            self.aligned_depth_intrinsics = (
                depth_frame.profile.as_video_stream_profile().get_intrinsics()
            )
            self.depth_intrinsics = self.aligned_depth_intrinsics
            color = np.asanyarray(color_frame.get_data())
            depth = np.asanyarray(depth_frame.get_data(), dtype=np.float32)
            depth_m = depth * depth_frame.get_units()
            depth_view = np.clip(depth_m / config.DEPTH_MAX_M * 255.0, 0, 255).astype(
                np.uint8
            )
            depth_view = np.dstack([depth_view, depth_view, depth_view])
            return color, depth_frame, depth_view
        except RuntimeError:
            # 相机拔插或 USB 带宽不足时交给上层循环重试。
            time.sleep(0.05)
            return None, None, None

    def stop(self) -> None:
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            finally:
                self.pipeline = None
                self.actual_serial = None
                self.color_intrinsics = None
                self.raw_depth_intrinsics = None
                self.aligned_depth_intrinsics = None
                self.depth_intrinsics = None

    def __enter__(self) -> "D435Camera":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

