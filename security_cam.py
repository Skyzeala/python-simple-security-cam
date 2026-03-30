#use this command to install everything: pip install opencv-python numpy

import cv2
import numpy as np
import time
from datetime import datetime
from collections import deque
import shutil
import os

# Settings
FAST_MOTION_THRESHOLD = 1400        # motion sensitivity for fast movement (lower = more sensitive)
SLOW_MOTION_THRESHOLD = 1800        # motion sensitivity for slower movement
SIGNIFICANT_MOTION_THRESHOLD = 3000 # trigger an extra alert if motion is significant
PRE_MOTION_TIME = 5                 # seconds to save in a rolling fashion
POST_MOTION_TIME = 10               # seconds to keep recording after motion stops
FPS = 30.0



def cleanup_old_files(min_free_gb=2, max_used_gb=5):
    folder = "."
    total, used, free = shutil.disk_usage(folder)

    free_gb = free / (1024 ** 3)

    # Get all mp4 files sorted by oldest first
    files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.endswith(".mp4")
    ]
    total_recordings_bytes = sum(os.path.getsize(f) for f in files)
    used_gb = total_recordings_bytes / (1024 ** 3)

    if free_gb >= min_free_gb and used_gb <= max_used_gb:
        return

    files.sort(key=os.path.getmtime)

    print("Reached maximum storage. Cleaning up old files...")
    for file in files:
        if free_gb >= min_free_gb and used_gb <= max_used_gb:
            break

        print("Deleting:", file)
        os.remove(file)
        time.sleep(1) #wait for file to be fully deleted

        files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.endswith(".mp4")
        ]

        total, used, free = shutil.disk_usage(folder)
        free_gb = free / (1024 ** 3)
        total_recordings_bytes = sum(os.path.getsize(f) for f in files)
        used_gb = total_recordings_bytes / (1024 ** 3)



print("Started program", datetime.now().strftime("%Y%m%d_%H%M%S"))

print("Initialization may take a few minutes...")

# The integer should correspond to the camera you want to use, 
# 0 represents the first camera the system can find, 1 the second, etc
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open camera")
print("Opened camera...")

ret, frame = cap.read()

if not ret or frame is None:
    raise RuntimeError("Could not read frame from camera")

time.sleep(5) # ignore the first few seconds of frame data

recording = False
significant = False
last_motion_time = 0
video_writer = None

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

# Create a buffer to store rolling frames
buffer_size = int(PRE_MOTION_TIME * FPS)
frame_buffer = deque(maxlen=buffer_size)

# Get frame size
ret, frame = cap.read()
height, width = frame.shape[:2]

prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
prev_gray = cv2.equalizeHist(prev_gray)
prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)

older_gray = prev_gray

print("Initialized, waiting for motion...")

while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        print("Failed to read a camera frame, trying again in 1 minute")
        time.sleep(60)
        continue

    #save to buffer
    frame_buffer.append(frame.copy())

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    frame_buffer_size = len(frame_buffer)
    older_gray = cv2.cvtColor(frame_buffer[0], cv2.COLOR_BGR2GRAY)
    older_gray = cv2.equalizeHist(older_gray)
    older_gray = cv2.GaussianBlur(older_gray, (21, 21), 0)

    # Frame difference
    frame_diff = cv2.absdiff(prev_gray, gray)
    thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)[1]

    older_frame_diff = cv2.absdiff(older_gray, gray)
    older_thresh = cv2.threshold(older_frame_diff, 25, 255, cv2.THRESH_BINARY)[1]

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    older_contours, _ = cv2.findContours(older_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    motion_detected = False

    for contour in contours:
        if cv2.contourArea(contour) > FAST_MOTION_THRESHOLD:
            motion_detected = True
            if not recording:
                print("Detected fast motion")
            if significant == False and cv2.contourArea(contour) > SIGNIFICANT_MOTION_THRESHOLD:
                print("DETECTED SIGNIFICANT MOTION")
                significant = True
            break
    if motion_detected == False: #if no fast motion detected, check slower movement
        for contour in older_contours:
            if cv2.contourArea(contour) > SLOW_MOTION_THRESHOLD:
                motion_detected = True
                if not recording:
                    print("Detected slow motion")
                if significant == False and cv2.contourArea(contour) > SIGNIFICANT_MOTION_THRESHOLD:
                    print("DETECTED SIGNIFICANT MOTION")
                    significant = True
                break

    if motion_detected:
        last_motion_time = time.time()

        if not recording:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"motion_{timestamp}.mp4"

            video_writer = cv2.VideoWriter(
                filename, fourcc, FPS, (width, height)
            )

            recording = True
            print(f"Recording started: {filename}")

            # Write buffered frames
            for buffered_frame in frame_buffer:
                video_writer.write(buffered_frame)

    if recording:
        video_writer.write(frame)

        if time.time() - last_motion_time > POST_MOTION_TIME:
            recording = False
            video_writer.release()
            video_writer = None      
            significant = False
            cleanup_old_files()
            print("Recording stopped")

    prev_gray = gray

    # Optional preview window
    cv2.imshow("Live Camera Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting security cam")
        break

cap.release()
if video_writer:
    video_writer.release()
cv2.destroyAllWindows()