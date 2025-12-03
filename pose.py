#!/usr/bin/env python3
import time
import csv
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO
import torch
import os
from datetime import datetime

# ---------------- CONFIG ----------------
ENGINE_PATH = "yolov8n.engine"   # TensorRT engine (if exists)
MODEL_PATH  = "yolov8n.pt"       # PyTorch fallback
IMG_W, IMG_H, FPS = 1280, 720, 30
CONF_THRES = 0.3

# Floor/world points in millimeters (converted from meters ×1000)
CALIBRATION_POINTS_WORLD = np.array([
    [0.0, 0.0],       # Marker 1
    [6000.0, 0.0],    # Marker 2 (6m → 6000mm)
    [0.0, 4000.0],    # Marker 3 (4m → 4000mm)
    [6000.0, 4000.0]  # Marker 4
], dtype=np.float32)

# Pixel coordinates clicked from marker.py
CALIBRATION_POINTS_CAMERA = np.array([
    [1068, 531],
    [908, 89],
    [515, 51],
    [195, 432]
], dtype=np.float32)

# ---------------- RealSense Setup ----------------
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, IMG_W, IMG_H, rs.format.bgr8, FPS)
config.enable_stream(rs.stream.depth, IMG_W, IMG_H, rs.format.z16, FPS)
profile = pipeline.start(config)
align = rs.align(rs.stream.color)

# Camera intrinsics
intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
fx, fy, cx, cy = intr.fx, intr.fy, intr.ppx, intr.ppy

# Depth filters
dec  = rs.decimation_filter(2)
spat = rs.spatial_filter()
temp = rs.temporal_filter()

# ---------------- YOLO Setup ----------------
if os.path.exists(ENGINE_PATH):
    print(f"[INFO] Using TensorRT engine: {ENGINE_PATH}")
    model = YOLO(ENGINE_PATH)   # TensorRT runs automatically on GPU
else:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using PyTorch model on {DEVICE.upper()}")
    model = YOLO(MODEL_PATH)
    model.to(DEVICE)

# ---------------- Homography ----------------
H, _ = cv2.findHomography(
    CALIBRATION_POINTS_CAMERA,
    CALIBRATION_POINTS_WORLD,
    method=cv2.RANSAC
)

# ---------------- Global Marker ----------------
GLOBAL_WORLD = (6900.0, 2775.0)  # Global origin in mm

# ---------------- FPS Helper ----------------
def update_fps():
    now = time.perf_counter()
    dt = max(1e-6, now - update_fps.prev)
    inst = 1.0 / dt
    update_fps.ema = (
        update_fps.alpha * update_fps.ema + (1 - update_fps.alpha) * inst
        if update_fps.ema > 0 else inst
    )
    update_fps.prev = now
    return update_fps.ema
update_fps.prev, update_fps.ema, update_fps.alpha = time.perf_counter(), 0.0, 0.9

# ---------------- Helper Functions ----------------
def robust_depth_m(depth_frame, u, v, k=5):
    """Median depth (m) around pixel (u,v)."""
    if depth_frame is None:
        return 0.0
    df = depth_frame.as_depth_frame()
    if df is None:
        return 0.0
    w, h = df.get_width(), df.get_height()
    if not (0 <= u < w and 0 <= v < h):
        return 0.0
    vals = [df.get_distance(xx, yy)
            for yy in range(max(0, v - k//2), min(h, v + k//2 + 1))
            for xx in range(max(0, u - k//2), min(w, u + k//2 + 1))]
    vals = [d for d in vals if d > 0]
    return float(np.median(vals)) if vals else 0.0

def pixel_to_world(u, v, H):
    """Project pixel -> floor coordinates (millimeters)."""
    pt_img = np.array([[[u, v]]], dtype=np.float32)
    pt_world = cv2.perspectiveTransform(pt_img, H)[0][0]
    return float(pt_world[0]), float(pt_world[1])

# ---------------- Draw Axis ----------------
def draw_axes(img, origin_px, length=100, scale=1):
    ox, oy = origin_px
    cv2.arrowedLine(img, (ox, oy), (ox + int(length*scale), oy), (0, 0, 255), 2, tipLength=0.1)  # X
    cv2.putText(img, "X →", (ox + int(length*scale) + 10, oy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.arrowedLine(img, (ox, oy), (ox, oy - int(length*scale)), (0, 255, 0), 2, tipLength=0.1)  # Y
    cv2.putText(img, "↑ Y", (ox - 40, oy - int(length*scale) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# ---------------- CSV Setup ----------------
CSV_FILE = "worker_positions.csv"
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Worker_ID", "X_global_mm", "Y_global_mm", "Distance_mm", "Range_mm"])

# ---------------- Main Loop ----------------
try:
    while True:
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color or not depth:
            continue

        depth = dec.process(depth)
        depth = spat.process(depth)
        depth = temp.process(depth)

        img = np.asanyarray(color.get_data())
        fps = update_fps()

        # Draw global marker and axes
        cv2.circle(img, (80, IMG_H - 80), 8, (255, 255, 255), -1)
        cv2.putText(img, "Global Origin (6900mm, 2775mm)", (100, IMG_H - 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        draw_axes(img, (80, IMG_H - 80), length=100, scale=1)

        # YOLO inference
        res = model(img, imgsz=640, conf=CONF_THRES, verbose=False)[0]
        boxes = res.boxes
        all_workers = []

        if boxes is not None:
            # Keep only 'person' detections
            person_boxes = [
                b for b, c in zip(boxes.xyxy.cpu().numpy().astype(int),
                                  boxes.cls.cpu().numpy().astype(int))
                if c == 0
            ]

            # Reset worker IDs per frame
            for worker_id, b in enumerate(person_boxes, start=1):
                x1, y1, x2, y2 = b
                u, v = (x1 + x2) // 2, int(y2)
                wx, wy = pixel_to_world(u, v, H)
                wx = 6000.0 - wx

                wx_global = GLOBAL_WORLD[0] + wx
                wy_global = GLOBAL_WORLD[1] + wy
                dx, dy = (wx_global - GLOBAL_WORLD[0]), (wy_global - GLOBAL_WORLD[1])
                dist_mm_floor = np.sqrt(dx**2 + dy**2)

                depth_m = robust_depth_m(depth, u, v, k=5)
                if depth_m > 0:
                    X = (u - cx) * depth_m / fx
                    Y = (v - cy) * depth_m / fy
                    Z = depth_m
                    range_mm = np.sqrt(X**2 + Y**2 + Z**2) * 1000
                else:
                    range_mm = 0.0

                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                all_workers.append((timestamp, worker_id, wx_global, wy_global, dist_mm_floor, range_mm))

                # Draw detection box + label
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"W{worker_id}: x={wx_global:.0f}, y={wy_global:.0f}, d={dist_mm_floor:.0f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                ty = max(0, y1 - th - 6)
                cv2.rectangle(img, (x1, ty), (x1 + tw + 6, ty + th + 6), (0, 0, 0), -1)
                cv2.putText(img, label, (x1 + 3, ty + th + 1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

            # Print + save detections
            if all_workers:
                print(f"Detected {len(all_workers)} worker(s):")
                with open(CSV_FILE, "a", newline="") as f:
                    writer = csv.writer(f)
                    for row in all_workers:
                        writer.writerow(row)
                        print(f"  Worker {row[1]} → X={row[2]:.1f}mm, Y={row[3]:.1f}mm, "
                              f"Dist={row[4]:.1f}mm, Range={row[5]:.1f}mm")

        # FPS overlay
        cv2.putText(img, f"FPS: {fps:.1f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.imshow("Worker Tracking", img)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print(f"[INFO] Worker positions saved to: {CSV_FILE}")

