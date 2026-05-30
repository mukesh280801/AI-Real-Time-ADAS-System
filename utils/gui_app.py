import tkinter as tk
from tkinter import Label, Button
from PIL import Image, ImageTk

import cv2
import torch
import numpy as np
import pyttsx3

from ultralytics import YOLO

# ---------------------------------
# Load YOLO
# ---------------------------------
yolo_model = YOLO("yolov8n.pt")

# ---------------------------------
# Voice Engine
# ---------------------------------
engine = pyttsx3.init()

last_warning = ""

# ---------------------------------
# Load MiDaS
# ---------------------------------
model_type = "MiDaS_small"

midas = torch.hub.load(
    "intel-isl/MiDaS",
    model_type
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

midas.to(device)

midas.eval()

# ---------------------------------
# MiDaS Transforms
# ---------------------------------
midas_transforms = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms"
)

transform = midas_transforms.small_transform

# ---------------------------------
# GUI Window
# ---------------------------------
root = tk.Tk()

root.title("AI-Based Real-Time ADAS System")

root.geometry("1100x800")

root.configure(bg="black")

# ---------------------------------
# Title
# ---------------------------------
title = Label(
    root,
    text="REAL-TIME LOW-COST ADAS SYSTEM",
    font=("Arial", 22, "bold"),
    fg="white",
    bg="black"
)

title.pack(pady=10)

# ---------------------------------
# Status Label
# ---------------------------------
status_label = Label(
    root,
    text="System Status: READY",
    font=("Arial", 14),
    fg="lime",
    bg="black"
)

status_label.pack()

# ---------------------------------
# Video Display
# ---------------------------------
video_label = Label(root)

video_label.pack()

# ---------------------------------
# Open Camera
# ---------------------------------
cap = cv2.VideoCapture(0)

running = False

# ---------------------------------
# Start System
# ---------------------------------
def start_system():

    global running

    running = True

    status_label.config(
        text="System Status: RUNNING",
        fg="green"
    )

    update_frame()

# ---------------------------------
# Stop System
# ---------------------------------
def stop_system():

    global running

    running = False

    status_label.config(
        text="System Status: STOPPED",
        fg="red"
    )

# ---------------------------------
# Main Frame Update
# ---------------------------------
def update_frame():

    global last_warning

    if running:

        ret, frame = cap.read()

        if ret:

            # Resize frame
            frame = cv2.resize(
                frame,
                (900, 600)
            )

            # ---------------------------------
            # YOLO Detection
            # ---------------------------------
            results = yolo_model(frame)

            boxes = results[0].boxes

            # ---------------------------------
            # Depth Estimation
            # ---------------------------------
            img_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            input_batch = transform(
                img_rgb
            ).to(device)

            with torch.no_grad():

                prediction = midas(
                    input_batch
                )

                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=img_rgb.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()

            depth_map = prediction.cpu().numpy()

            # Normalize depth map
            depth_map = cv2.normalize(
                depth_map,
                None,
                0,
                1,
                cv2.NORM_MINMAX
            )

            # ---------------------------------
            # Process Objects
            # ---------------------------------
            for box in boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                cls = int(box.cls[0])

                conf = float(box.conf[0])

                if conf < 0.5:
                    continue

                label = yolo_model.names[cls]

                # Center point
                cx = int((x1 + x2) / 2)

                cy = int((y1 + y2) / 2)

                h, w = depth_map.shape

                cx = min(max(cx, 0), w - 1)

                cy = min(max(cy, 0), h - 1)

                # ---------------------------------
                # Distance Estimation
                # ---------------------------------
                depth_value = depth_map[cy, cx]

                distance_meters = round(
                    (1 - depth_value) * 10,
                    2
                )

                # ---------------------------------
                # Danger Levels
                # ---------------------------------
                if distance_meters < 2:

                    status = "DANGER"

                    color = (0, 0, 255)

                    warning_message = (
                        f"Warning! {label} too close"
                    )

                    # Voice Alert
                    if warning_message != last_warning:

                        engine.say(warning_message)

                        engine.runAndWait()

                        last_warning = warning_message

                elif distance_meters < 5:

                    status = "WARNING"

                    color = (0, 255, 255)

                else:

                    status = "SAFE"

                    color = (0, 255, 0)

                # ---------------------------------
                # Draw Bounding Box
                # ---------------------------------
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # ---------------------------------
                # Display Text
                # ---------------------------------
                text = (
                    f"{label} | "
                    f"{distance_meters}m | "
                    f"{status}"
                )

                cv2.putText(
                    frame,
                    text,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

            # ---------------------------------
            # Convert for Tkinter
            # ---------------------------------
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            img = Image.fromarray(frame)

            imgtk = ImageTk.PhotoImage(image=img)

            video_label.imgtk = imgtk

            video_label.configure(image=imgtk)

        video_label.after(10, update_frame)

# ---------------------------------
# Buttons
# ---------------------------------
start_btn = Button(
    root,
    text="START SYSTEM",
    command=start_system,
    font=("Arial", 14, "bold"),
    bg="green",
    fg="white",
    width=20
)

start_btn.pack(pady=10)

stop_btn = Button(
    root,
    text="STOP SYSTEM",
    command=stop_system,
    font=("Arial", 14, "bold"),
    bg="red",
    fg="white",
    width=20
)

stop_btn.pack(pady=10)

# ---------------------------------
# Close Window
# ---------------------------------
def on_closing():

    cap.release()

    root.destroy()

root.protocol(
    "WM_DELETE_WINDOW",
    on_closing
)

# ---------------------------------
# Run GUI
# ---------------------------------
root.mainloop()