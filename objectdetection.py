import cv2
import time
import serial
from ultralytics import YOLO
import numpy as np
import os
import torch

# ---------------------------- Configuration ----------------------------
# --- Model & Accuracy ---
MODEL_PATH = "yolov8m.pt"
CONF_THR = 0.5

# --- Stability Control ---
STOP_PERSISTENCE = 3

# --- Zone Control ---
CENTER_ZONE_WIDTH = 0.4 

# --- Calibration Distances ---
STOP_DISTANCE_CM = 15
SLOW_DISTANCE_CM = 50

# --- File, Camera & Arduino Settings ---
CONFIG_FILE = "distance_thresholds.npz"
CAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TEST_MODE = False
# IMPORTANT: Replace this with your actual port name.
# On Mac/Linux, find it by running `ls /dev/cu.*` or `ls /dev/tty.*` in your terminal.
SERIAL_PORT = '/dev/ttyUSB0' # <-- EXAMPLE: REPLACE THIS

# --- OBJECT DETECTION CUSTOMIZATION ---
# This list controls which objects the robot will react to.
RELEVANT_CLASSES = None;

# ----------------- Load Saved Calibration or Initialize -----------------
stop_threshold_area = None
slow_threshold_area = None
calibrated = False
calibration_step = 'stop'

if os.path.exists(CONFIG_FILE):
    try:
        data = np.load(CONFIG_FILE)
        stop_threshold_area = int(data['stop_area'])
        slow_threshold_area = int(data['slow_area'])
        calibrated = True
        print(f"✅ Loaded saved thresholds: STOP Area at {stop_threshold_area} px², SLOW Area at {slow_threshold_area} px²")
    except Exception as e:
        print(f"⚠️ Could not load config file. Re-calibration is needed. Error: {e}")
else:
    print("➡️ Calibration needed. No config file found.")

# ---------------------------- YOLO Model (The "Brain" of Detection) ----------------------------
model = YOLO(MODEL_PATH)

# ---------------------------- Arduino Connection ----------------------------
arduino = None
if not TEST_MODE:
    try:
        arduino = serial.Serial(SERIAL_PORT, 9600, timeout=1)
        time.sleep(2)
        print(f"✅ Arduino connected on {SERIAL_PORT}")
    except Exception as e:
        print(f"⚠️ Arduino not found on {SERIAL_PORT}. Running in TEST_MODE. Error: {e}")
        TEST_MODE = True

# ---------------------------- Main Loop Variables ----------------------------
last_command = None
cv2.namedWindow("Detection", cv2.WINDOW_NORMAL)
left_boundary = int(FRAME_WIDTH * (0.5 - CENTER_ZONE_WIDTH / 2))
right_boundary = int(FRAME_WIDTH * (0.5 + CENTER_ZONE_WIDTH / 2))
stop_counter = 0

# ---------------------------- Start YOLO Tracker Stream ----------------------------
results = model.track(source=CAM_INDEX, device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu", conf=CONF_THR, stream=True, imgsz=(FRAME_WIDTH, FRAME_HEIGHT), persist=True)

for r in results:
    frame = r.orig_img.copy()
    detections = []
    
    if r.boxes is not None and len(r.boxes) > 0:
        for box in r.boxes:
            if box.id is None: continue
            
            label = model.names[int(box.cls[0])]
            
            if RELEVANT_CLASSES is None or label in RELEVANT_CLASSES:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                track_id = int(box.id[0])
                detections.append(([x1, y1, x2, y2], label, track_id))

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

    # --- NEW FEATURE: PRESS 'r' TO RE-CALIBRATE ---
    if key == ord("r"):
        print("➡️ Re-calibration initiated by user.")
        calibrated = False
        calibration_step = 'stop'
        # Delete the old config file to ensure a fresh start
        if os.path.exists(CONFIG_FILE):
            os.remove(CONFIG_FILE)
            print(f"🗑️ Deleted old config file: {CONFIG_FILE}")

    # --- CALIBRATION ROUTINE ---
    if not calibrated:
        if calibration_step == 'stop':
            prompt_text = f"Place object at STOP distance ({STOP_DISTANCE_CM}cm) and press 'c'"
        else: # 'slow' step
            prompt_text = f"Place object at SLOW distance ({SLOW_DISTANCE_CM}cm) and press 'c'"
        
        cv2.putText(frame, "CALIBRATION MODE (Press 'r' to restart)", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frame, prompt_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        if key == ord("c") and len(detections) > 0:
            calib_detection = max(detections, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))
            x1, y1, x2, y2 = calib_detection[0]
            box_area = (x2 - x1) * (y2 - y1)

            if calibration_step == 'stop':
                stop_threshold_area = box_area
                print(f"✅ 'STOP' distance calibrated. Area threshold: {stop_threshold_area} px²")
                calibration_step = 'slow'
            
            elif calibration_step == 'slow':
                slow_threshold_area = box_area
                print(f"✅ 'SLOW' distance calibrated. Area threshold: {slow_threshold_area} px²")
                np.savez(CONFIG_FILE, stop_area=stop_threshold_area, slow_area=slow_threshold_area)
                print(f"💾 Calibration data saved to {CONFIG_FILE}")
                calibrated = True
        
        cv2.imshow("Detection", frame)
        continue

    # --- Determine Commands based on Detections ---
    speed_command = "MOVE"
    direction_command = "FORWARD"
    if calibrated and len(detections) > 0:
        closest_detection = max(detections, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))
        bbox, label, track_id = closest_detection
        x1, y1, x2, y2 = bbox
        box_area = (x2 - x1) * (y2 - y1)
        
        if box_area >= stop_threshold_area: stop_counter += 1
        else: stop_counter = 0
        
        if stop_counter >= STOP_PERSISTENCE: speed_command = "STOP"
        elif box_area >= slow_threshold_area: speed_command = "SLOW"
        else: speed_command = "MOVE"
        
        box_center_x = (x1 + x2) // 2
        direction_command = "RIGHT" if box_center_x < left_boundary else "LEFT" if box_center_x > right_boundary else "FORWARD"
    else:
        stop_counter = 0
        
    final_command = "STOP" if speed_command == "STOP" else f"{speed_command}_{direction_command}"
    
    if final_command != last_command:
        if arduino and not TEST_MODE: arduino.write((final_command + "\n").encode())
        print(f"Sending command: {final_command}")
        last_command = final_command
        
    cv2.line(frame, (left_boundary, 0), (left_boundary, FRAME_HEIGHT), (255, 255, 0), 2)
    cv2.line(frame, (right_boundary, 0), (right_boundary, FRAME_HEIGHT), (255, 255, 0), 2)
    
    for bbox, label, track_id in detections:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} (ID {track_id})", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
    cv2.putText(frame, final_command, (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 6, cv2.LINE_AA)
    cv2.putText(frame, "Press 'r' to re-calibrate", (10, FRAME_HEIGHT - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow("Detection", frame)

# --- Cleanup ---
cv2.destroyAllWindows()
if arduino: arduino.close()
