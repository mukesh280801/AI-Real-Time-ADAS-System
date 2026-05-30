import cv2
import pyttsx3

# ---------------------------------
# Voice Engine
# ---------------------------------
engine = pyttsx3.init()

# ---------------------------------
# Load Haar Cascades
# ---------------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_eye.xml'
)

# ---------------------------------
# Open Camera
# ---------------------------------
cap = cv2.VideoCapture(0)

# Eye closure counter
closed_eyes_frames = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Resize frame
    frame = cv2.resize(frame, (640, 480))

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        1.3,
        5
    )

    for (x, y, w, h) in faces:

        # Draw face box
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        # Face region
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        # Detect eyes
        eyes = eye_cascade.detectMultiScale(roi_gray)

        # ---------------------------------
        # If Eyes Detected
        # ---------------------------------
        if len(eyes) >= 2:

            closed_eyes_frames = 0

            status = "AWAKE"
            color = (0, 255, 0)

        else:

            closed_eyes_frames += 1

            status = "DROWSY"
            color = (0, 0, 255)

        # Draw eye boxes
        for (ex, ey, ew, eh) in eyes:

            cv2.rectangle(
                roi_color,
                (ex, ey),
                (ex + ew, ey + eh),
                (0, 255, 0),
                2
            )

        # ---------------------------------
        # Drowsiness Alert
        # ---------------------------------
        if closed_eyes_frames > 15:

            cv2.putText(
                frame,
                "DROWSINESS ALERT!",
                (180, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

            engine.say("Wake up driver")
            engine.runAndWait()

        # ---------------------------------
        # Status Display
        # ---------------------------------
        cv2.putText(
            frame,
            status,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    # ---------------------------------
    # Project Title
    # ---------------------------------
    cv2.putText(
        frame,
        "DRIVER DROWSINESS DETECTION",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    # ---------------------------------
    # Show Output
    # ---------------------------------
    cv2.imshow("Drowsiness Detection", frame)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------------------------------
# Release Resources
# ---------------------------------
cap.release()
cv2.destroyAllWindows()