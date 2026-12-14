# -*- coding: utf-8 -*-
"""Shared cap detection for verification and automatic grasping."""
import cv2
import numpy as np
import time

import config
from geometry import median_depth_point
from text_render import draw_texts


def load_cap_detector():
    """Warm up before connecting hardware, and verify requested CUDA is active."""
    started = time.perf_counter()
    print("正在导入 Ultralytics / ONNX Runtime...", flush=True)
    import_started = time.perf_counter()
    from ultralytics import YOLO
    print(
        f"推理依赖导入完成，用时 {time.perf_counter() - import_started:.1f} 秒。",
        flush=True,
    )
    model_load_started = time.perf_counter()
    model = YOLO(str(config.YOLO_MODEL_PATH), task="detect")
    print(
        f"ONNX 模型载入完成，用时 {time.perf_counter() - model_load_started:.1f} 秒；"
        "正在创建推理器并预热 GPU。",
        flush=True,
    )
    names = model.names
    available_names = [str(names[key]) for key in sorted(names)] if isinstance(names, dict) else [str(name) for name in names]
    target_name = config.TARGET_CLASS_NAME
    if target_name is not None and str(target_name).casefold() not in {name.casefold() for name in available_names}:
        raise RuntimeError(
            f"配置的目标类别 {target_name!r} 不在模型类别中；当前模型类别：{', '.join(available_names)}。"
        )
    warmup_started = time.perf_counter()
    model.predict(np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), dtype=np.uint8),
                  device=config.YOLO_DEVICE, verbose=False)
    print(
        f"GPU 预热完成，用时 {time.perf_counter() - warmup_started:.1f} 秒；"
        f"模型启动总用时 {time.perf_counter() - started:.1f} 秒。",
        flush=True,
    )
    providers = model.predictor.model.session.get_providers()
    if str(config.YOLO_DEVICE).lower() != "cpu" and "CUDAExecutionProvider" not in providers:
        raise RuntimeError(f"已要求 GPU，但 ONNX 实际执行器是 {providers}；请检查项目 GPU 依赖。")
    print(f"目标类别：{target_name if target_name is not None else '全部类别'}；"
          f"检测设备：{config.YOLO_DEVICE}，ONNX 执行器：{providers}")
    return model


def detect_caps(model, color, depth_frame, intrinsics, target_class_name=...,
                confidence=None):
    threshold = config.DETECTION_CONFIDENCE if confidence is None else float(confidence)
    results = model.predict(color, conf=threshold,
                            device=config.YOLO_DEVICE, verbose=False)
    if target_class_name is ...:
        target_class_name = config.TARGET_CLASS_NAME
    candidates = []
    if results and results[0].boxes is not None:
        result = results[0]
        for box in result.boxes:
            class_id = int(box.cls.item())
            name = str(result.names[class_id]).lower()
            if target_class_name is not None and name.casefold() != str(target_class_name).casefold():
                continue
            bbox = [float(v) for v in box.xyxy[0].cpu().tolist()]
            if depth_frame is None:
                point, count = None, 0
            else:
                point, count = median_depth_point(depth_frame, intrinsics, bbox)
            candidates.append({"name": name, "confidence": float(box.conf.item()),
                               "bbox": bbox, "point_camera": point,
                               "valid_depth_count": count})
    return sorted(candidates, key=lambda item: item["confidence"], reverse=True)


def draw_caps(color, candidates):
    canvas = color.copy()
    labels = []
    for item in candidates:
        x1, y1, x2, y2 = map(int, item["bbox"])
        point = item["point_camera"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
        depth = "INVALID" if point is None else f"{point[2]:.3f}m"
        labels.append((f"{item['name']} {item['confidence']:.2f} depth={depth} n={item['valid_depth_count']}",
                       (max(0, x1), max(40, y1-25)), 18, (0, 255, 0), 1))
    draw_texts(canvas, labels)
    return canvas


def detect_target(model, color, depth_frame, intrinsics):
    items = detect_caps(model, color, depth_frame, intrinsics)
    candidate = next((item for item in items if item["point_camera"] is not None), None)
    return candidate, draw_caps(color, items)


def refine_white_part_center_rgb(color, bbox):
    """Return the RGB-derived center of a white part inside a YOLO crop.

    This is intentionally depth-free. A bright, low-saturation mask is restricted
    to the detector box; the largest plausible contour is fitted with an ellipse.
    Returns (u, v, debug_mask) or None when the crop is ambiguous.
    """
    image = np.asarray(color)
    if image.ndim != 3 or image.shape[2] < 3:
        return None
    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None
    crop = image[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 145]), np.array([180, 105, 255]))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contours = [c for c in contours if cv2.contourArea(c) >= 30]
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area < 30 or len(contour) < 5:
        return None
    bx, by, bw, bh = cv2.boundingRect(contour)
    crop_area = float((x2 - x1) * (y2 - y1))
    if area / crop_area > 0.85 or min(bw, bh) < 5:
        return None
    (cx, cy), axes, _ = cv2.fitEllipse(contour)
    return (float(cx + x1), float(cy + y1), mask)


def refine_white_part_head_center_rgb(color, bbox, head_fraction=0.72):
    """Estimate the small round head center on the tapered end of a white part.

    The assembly support visible in the current camera view is elongated: its
    body centroid is not the mating center. We use the principal axis, identify
    the narrower end from the silhouette widths, then take a small cross-section
    around the empirically marked head location (72% from the wide end).
    Ambiguous or clipped silhouettes are rejected instead of producing a guess.
    """
    image = np.asarray(color)
    if image.ndim != 3 or image.shape[2] < 3:
        return None
    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None

    crop = image[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 145]), np.array([180, 105, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [contour for contour in contours if cv2.contourArea(contour) >= 30]
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    silhouette = np.zeros_like(mask)
    cv2.drawContours(silhouette, [contour], -1, 255, thickness=cv2.FILLED)
    ys, xs = np.where(silhouette > 0)
    if len(xs) < 40:
        return None
    points = np.column_stack((xs, ys)).astype(float)
    center = points.mean(axis=0)
    covariance = np.cov(points.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if eigenvalues[-1] <= 0 or eigenvalues[-1] / max(eigenvalues[0], 1e-9) < 1.3:
        return None
    axis = eigenvectors[:, -1]
    normal = eigenvectors[:, 0]
    axial = (points - center) @ axis
    lateral = (points - center) @ normal
    axial_min, axial_max = float(axial.min()), float(axial.max())
    length = axial_max - axial_min
    if length < 12:
        return None

    def end_width(start_fraction, end_fraction):
        start = axial_min + start_fraction * length
        end = axial_min + end_fraction * length
        selection = (axial >= start) & (axial <= end)
        if np.count_nonzero(selection) < 8:
            return None
        return float(np.percentile(lateral[selection], 95) - np.percentile(lateral[selection], 5))

    width_at_min = end_width(0.05, 0.20)
    width_at_max = end_width(0.80, 0.95)
    if width_at_min is None or width_at_max is None:
        return None
    wider, narrower = sorted((width_at_min, width_at_max), reverse=True)
    if wider < 8 or narrower / wider > 0.82:
        return None

    # Orient the normalized axis from the broad body toward the smaller head.
    if width_at_max < width_at_min:
        head_position = (axial - axial_min) / length
    else:
        head_position = (axial_max - axial) / length
    fraction = float(head_fraction)
    if not 0.55 <= fraction <= 0.88:
        raise ValueError("head_fraction 必须在 0.55 到 0.88 之间。")
    band = np.abs(head_position - fraction) <= 0.025
    if np.count_nonzero(band) < 8:
        return None
    head_center = points[band].mean(axis=0) + np.array([x1, y1], dtype=float)
    return float(head_center[0]), float(head_center[1]), mask


def refine_detection_point_rgb(color, bbox, point_camera, intrinsics):
    """Use RGB contour center for XY and the detector's valid depth for Z."""
    refined = refine_white_part_center_rgb(color, bbox)
    if refined is None or point_camera is None:
        return None
    u, v, _ = refined
    z = float(np.asarray(point_camera, dtype=float).reshape(3)[2])
    import pyrealsense2 as rs
    xyz = rs.rs2_deproject_pixel_to_point(intrinsics, [u, v], z)
    return np.asarray(xyz, dtype=float), (u, v)
