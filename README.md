

## Overview
This project implements a real-time worker tracking system using Intel RealSense depth cameras and the YOLOv8 object detection model. It detects people in the video stream, estimates their floor positions in millimeters, and calculates distance and range measurements using depth data. Detected worker positions are displayed visually and saved to a CSV file.

## Features
- Real-time capture of color and depth streams from a RealSense camera.
- YOLOv8-based detection of people within the color image.
- Homography-based mapping from camera pixels to calibrated floor/world coordinates.
- Depth filtering and median depth extraction for robust distance measurement.
- Visualization of detections with bounding boxes and axis overlays.
- Saving timestamped worker positions (x, y in global mm, floor distance, 3D range) to CSV..

## Requirements
- Python 3.10
- OpenCV (cv2)
- NumPy
- pyrealsense2 (Intel RealSense SDK)
- torch and ultralytics YOLOv8
- A compatible RealSense camera (e.g., D415, D435, or similar)
- GPU recommended for TensorRT acceleration or PyTorch CUDA fallback

## Setup Instructions
1. Install dependencies:
   ```
   pip install opencv-python numpy pyrealsense2 torch ultralytics
   ```

2. Connect and configure your RealSense camera.

3. Prepare the YOLOv8 model:
   - Either provide the TensorRT engine (`yolov8n.engine`) for GPU acceleration, or
   - Download the PyTorch model (`yolov8n.pt`) for CPU/GPU fallback.

4. Adjust calibration points in the script (`CALIBRATION_POINTS_CAMERA` and `CALIBRATION_POINTS_WORLD`) for your physical setup.

## Usage
- Run the script:
  ```
  python3 pose.py
  ```
- The display window will open showing live camera feed with detected workers highlighted with bounding boxes and labels containing their global position and distance.


