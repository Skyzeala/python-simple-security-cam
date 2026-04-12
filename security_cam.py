#use this command to install everything: pip install opencv-python numpy

import cv2
import numpy as np
import time
from datetime import datetime
from collections import deque
import shutil
import os

# Settings
CALIBRATION_MODE = True             # a mode to aid in calibrating the other settings

FAST_MOTION_THRESHOLD = 1400        # motion sensitivity for fast movement (lower = more sensitive)
SLOW_MOTION_THRESHOLD = 1800        # motion sensitivity for slower movement
SIGNIFICANT_MOTION_THRESHOLD = 3000 # trigger an extra alert if motion is significant

DARK_CUTOFF = 30                    # any dark less than this will be perceived as this
BLUR_KERNEL = 21                    # kernel size for gaussian blur

RIGHT_DET_CROP = 200                # crop detection area 
LEFT_DET_CROP = 100                 # crop detection area
TOP_DET_CROP = 100                  # crop detection area
BOT_DET_CROP = 0                    # crop detection area

MAX_RECORDING_TIME = 30*60          # Max recording time in seconds
PRE_MOTION_TIME = 5                 # seconds to save in a rolling fashion
POST_MOTION_TIME = 10               # seconds to keep recording after motion stops
FPS = 27.0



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

time.sleep(5) # let the camera adjust

height, width = frame.shape[:2]
print("Video dimensions:", width, "x", height)

recording = False
recording_start_time = 0
significant = False
last_motion_time = 0
video_writer = None

fourcc = cv2.VideoWriter_fourcc(*"mp4v")


# Create a buffer to store rolling frames
buffer_size = int(PRE_MOTION_TIME * FPS)
frame_buffer = deque(maxlen=buffer_size)

# Get frame size
ret, frame = cap.read()

roi = frame[TOP_DET_CROP:height-BOT_DET_CROP, LEFT_DET_CROP:width-RIGHT_DET_CROP]
prev_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
prev_gray = np.clip(prev_gray, DARK_CUTOFF, 230)
prev_gray = cv2.equalizeHist(prev_gray)
prev_gray = cv2.GaussianBlur(prev_gray, (BLUR_KERNEL, BLUR_KERNEL), 0)

older_gray = prev_gray

print("Initialized, waiting for motion...")

while True:
    motion_detected = False
    ret, frame = cap.read()

    if not ret or frame is None:
        print("Camera disconnected. Reconnecting...")
        if recording:
            print("Stopping recording due to disconnect")
            video_writer.release()
            recording = False

        cap.release()
        time.sleep(10)

        cap = cv2.VideoCapture(0)
        continue

    #save to buffer
    frame_buffer.append(frame.copy())

    roi = frame[TOP_DET_CROP:height-BOT_DET_CROP, LEFT_DET_CROP:width-RIGHT_DET_CROP]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = np.clip(gray, DARK_CUTOFF, 240)
    avg_brightness = np.mean(gray)
    gray = cv2.equalizeHist(gray)
    gray = cv2.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)

    if len(frame_buffer) > 0:
        older_frame = frame_buffer[0]
    else:
        older_frame = frame
    older_roi = older_frame[TOP_DET_CROP:height-BOT_DET_CROP, LEFT_DET_CROP:width-RIGHT_DET_CROP]
    older_gray = cv2.cvtColor(older_roi, cv2.COLOR_BGR2GRAY)
    older_gray = np.clip(older_gray, DARK_CUTOFF, 240)
    older_gray = cv2.equalizeHist(older_gray)
    older_gray = cv2.GaussianBlur(older_gray, (BLUR_KERNEL, BLUR_KERNEL), 0)

    if avg_brightness > 10:
        # Frame difference
        frame_diff = cv2.absdiff(prev_gray, gray)
        thresh = cv2.threshold(frame_diff, DARK_CUTOFF, 255, cv2.THRESH_BINARY)[1]
        if CALIBRATION_MODE:
            cv2.imshow("diff", frame_diff)
            cv2.imshow("thresh", thresh)
            print()
            print("max diff:", np.max(frame_diff))
            print("avg diff:", np.mean(frame_diff))

        older_frame_diff = cv2.absdiff(older_gray, gray)
        older_thresh = cv2.threshold(older_frame_diff, DARK_CUTOFF, 255, cv2.THRESH_BINARY)[1]

        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        older_contours, _ = cv2.findContours(older_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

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

                video_writer = cv2.VideoWriter(filename, fourcc, FPS, (width, height))

                recording = True
                recording_start_time = time.time()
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
        elif time.time() - recording_start_time >= MAX_RECORDING_TIME:
            print("Clip too long, splitting...")
            video_writer.release()

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"motion_{timestamp}.mp4"

            video_writer = cv2.VideoWriter(filename, fourcc, FPS, (width, height))

            recording_start_time = time.time()
            print(f"New recording started: {filename}")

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