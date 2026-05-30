from ultralytics import YOLO
import cv2
import torch
import numpy as np
import pyttsx3
import time

# ---------------------------------
# Load YOLO Model
# ---------------------------------
yolo_model = YOLO("yolov8n.pt")

# ---------------------------------
# Voice Engine
# ---------------------------------
engine = pyttsx3.init()

# Reduce repeated warnings
last_warning = ""

# ---------------------------------
# Load MiDaS Model
# ---------------------------------
model_type = "MiDaS_small"

midas = torch.hub.load("intel-isl/MiDaS", model_type)

# GPU Support
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

midas.to(device)
midas.eval()

# ---------------------------------
# Load MiDaS Transforms
# ---------------------------------
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")

transform = midas_transforms.small_transform

# ---------------------------------
# Open Camera
# ---------------------------------
cap = cv2.VideoCapture(0)

# Check Camera
if not cap.isOpened():
    print("ERROR: Cannot open camera")
    exit()

# ---------------------------------
# Set Camera Resolution
# ---------------------------------
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ---------------------------------
# Video Writer
# ---------------------------------
fourcc = cv2.VideoWriter_fourcc(*'XVID')

out = cv2.VideoWriter(
    'outputs/adas_output.avi',
    fourcc,
    20.0,
    (640, 480)
)

# ---------------------------------
# Traffic Sign Classes
# ---------------------------------
traffic_objects = [
    "traffic light",
    "stop sign"
]

# ---------------------------------
# FPS Calculation
# ---------------------------------
prev_time = 0

# ---------------------------------
# Main Loop
# ---------------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        break

    # Resize frame
    frame = cv2.resize(frame, (640, 480))

    # ---------------------------------
    # YOLO Detection
    # ---------------------------------
    results = yolo_model(frame)

    boxes = results[0].boxes

    # ---------------------------------
    # Depth Estimation
    # ---------------------------------
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    input_batch = transform(img_rgb).to(device)

    with torch.no_grad():

        prediction = midas(input_batch)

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
    # Process Detected Objects
    # ---------------------------------
    for box in boxes:

        # Bounding Box
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Class ID
        cls = int(box.cls[0])

        # Confidence
        conf = float(box.conf[0])

        # Skip low confidence detections
        if conf < 0.5:
            continue

        # Object Label
        label = yolo_model.names[cls]

        # Center Point
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        # Prevent index errors
        h, w = depth_map.shape

        cx = min(max(cx, 0), w - 1)
        cy = min(max(cy, 0), h - 1)

        # ---------------------------------
        # Depth Value
        # ---------------------------------
        depth_value = depth_map[cy, cx]

        # Approximate Distance
        distance_meters = round((1 - depth_value) * 10, 2)

        # ---------------------------------
        # Distance Status
        # ---------------------------------
        if distance_meters < 2:

            distance_status = "DANGER"
            color = (0, 0, 255)

            warning_message = f"Warning! {label} too close"

            # Voice Alert
            if warning_message != last_warning:

                print(warning_message)

                engine.say(warning_message)
                engine.runAndWait()

                last_warning = warning_message

        elif distance_meters < 5:

            distance_status = "WARNING"
            color = (0, 255, 255)

        else:

            distance_status = "SAFE"
            color = (0, 255, 0)

        # ---------------------------------
        # Traffic Sign Detection
        # ---------------------------------
        if label in traffic_objects:

            text = f"TRAFFIC SIGN: {label}"

            color = (255, 0, 0)

        else:

            text = f"{label} | {distance_meters}m | {distance_status}"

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
        # Draw Label
        # ---------------------------------
        cv2.putText(
            frame,
            text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    # ---------------------------------
    # FPS Display
    # ---------------------------------
    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    fps_text = f"FPS: {int(fps)}"

    cv2.putText(
        frame,
        fps_text,
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )

    # ---------------------------------
    # Project Title
    # ---------------------------------
    cv2.putText(
        frame,
        "REAL-TIME LOW-COST ADAS SYSTEM",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )

    # ---------------------------------
    # Save Output Video
    # ---------------------------------
    out.write(frame)

    # ---------------------------------
    # Show Output
    # ---------------------------------
    cv2.imshow("ADAS System", frame)

    # ---------------------------------
    # Quit
    # ---------------------------------
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------------------------------
# Release Resources
# ---------------------------------
cap.release()

out.release()

cv2.destroyAllWindows()