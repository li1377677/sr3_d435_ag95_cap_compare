"""Offline verification; --hardware adds bounded camera/network reads only."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import socket
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", action="store_true")
    args = parser.parse_args()
    import config
    report = {"python": sys.version, "executable": sys.executable, "modules": {}}
    for name in ("numpy", "scipy", "cv2", "pyrealsense2", "PIL", "torch", "ultralytics", "onnxruntime", "serial"):
        start = time.monotonic()
        module = importlib.import_module(name)
        report["modules"][name] = {"file": module.__file__, "version": getattr(module, "__version__", "unknown")}
        print(f"IMPORT OK: {name} ({time.monotonic()-start:.1f}s)", flush=True)
    from sr3_robot import _load_sdk
    sdk = _load_sdk()
    report["sdk"] = str(Path(sdk.__file__).resolve())
    print("SDK OK:", report["sdk"], flush=True)
    import numpy as np
    from geometry import load_cam2flange, configured_grasp_rpy, flange_pose_for_grasp, pose_rpy_to_matrix
    try:
        transform = load_cam2flange()
        assert np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
        report["calibration"] = "OK"
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        report["calibration"] = {"requires_calibration": True, "reason": str(exc)}
        print("CALIBRATION REQUIRED:", exc, flush=True)
    point = np.array([0.2, 0.3, 0.1])
    pose = flange_pose_for_grasp(point, np.r_[np.zeros(3), configured_grasp_rpy()])
    actual = pose_rpy_to_matrix(pose) @ np.r_[config.GRIPPER_GRASP_OFFSET_TOOL_M, 1.0]
    assert np.allclose(actual[:3], point)
    from cap_vision import load_cap_detector
    model = load_cap_detector()
    result = model.predict(np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), dtype=np.uint8), device=config.YOLO_DEVICE, verbose=False)
    report["onnx_session_providers"] = model.predictor.model.session.get_providers()
    report["model_names"] = result[0].names
    report["model_inference"] = "OK: blank image (not detection accuracy)"
    for name in ("handeye_calibrate", "teach_place", "teach_cap_grasp", "compare_cap_grasp", "auto_grasp", "assembly", "force_cycle"):
        importlib.import_module(name)
    print("MODEL AND ENTRYPOINT IMPORTS OK", flush=True)
    if args.hardware:
        import pyrealsense2 as rs
        report["cameras"] = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
        report["network"] = {}
        for port in (1337, 6001, 7000):
            with socket.socket() as conn:
                conn.settimeout(1)
                report["network"][str(port)] = conn.connect_ex((config.ROBOT_IP, port)) == 0
        if config.CAMERA_SERIAL in report["cameras"]:
            from d435_camera import D435Camera
            with D435Camera() as camera:
                color, depth, _ = camera.get_frames()
                report["camera_stream"] = {"color_shape": list(color.shape), "depth_size": [depth.get_width(), depth.get_height()]}
                profile = camera.pipeline.get_active_profile()
                report["camera_stream"]["color_fps"] = profile.get_stream(rs.stream.color).fps()
                report["camera_stream"]["depth_fps"] = profile.get_stream(rs.stream.depth).fps()
    config.DATA_DIR.mkdir(exist_ok=True, parents=True)
    report_name = "hardware_report.json" if args.hardware else "environment_report.json"
    (config.DATA_DIR / report_name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
