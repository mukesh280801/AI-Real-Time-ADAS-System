import cv2
import numpy as np

# Open camera
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Resize frame
    frame = cv2.resize(frame, (640, 480))

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Blur image
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blur, 50, 150)

    # Region of Interest
    height = edges.shape[0]

    polygons = np.array([
        [(0, height), (640, height), (320, 250)]
    ])

    mask = np.zeros_like(edges)

    cv2.fillPoly(mask, polygons, 255)

    cropped_edges = cv2.bitwise_and(edges, mask)

    # Detect lines
    lines = cv2.HoughLinesP(
        cropped_edges,
        2,
        np.pi / 180,
        100,
        np.array([]),
        minLineLength=40,
        maxLineGap=5
    )

    # Draw lines
    if lines is not None:

        for line in lines:

            x1, y1, x2, y2 = line.reshape(4)

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                5
            )

    # Title
    cv2.putText(
        frame,
        "LANE DETECTION SYSTEM",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
    )

    # Show output
    cv2.imshow("Lane Detection", frame)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()