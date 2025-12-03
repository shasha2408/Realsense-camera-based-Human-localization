#!/usr/bin/env python3
import cv2
import pyrealsense2 as rs
import numpy as np

IMG_W, IMG_H, FPS = 1280, 720, 30
points = []

def mouse_click(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Clicked: {(x, y)}")
        cv2.circle(param, (x, y), 5, (0, 0, 255), -1)

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, IMG_W, IMG_H, rs.format.bgr8, FPS)
profile = pipeline.start(config)

cv2.namedWindow("Click Markers", cv2.WINDOW_NORMAL)

try:
    while True:
        frames = pipeline.wait_for_frames()
        color = frames.get_color_frame()
        if not color:
            continue

        img = np.asanyarray(color.get_data())
        cv2.setMouseCallback("Click Markers", mouse_click, img)

        cv2.imshow("Click Markers", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or len(points) >= 4:
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()

print("Final clicked points:", points)
