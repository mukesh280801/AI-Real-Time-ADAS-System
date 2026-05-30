import cv2
import torch
import matplotlib.pyplot as plt

# Load MiDaS model
model_type = "MiDaS_small"

midas = torch.hub.load("intel-isl/MiDaS", model_type)

# Use GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
midas.to(device)
midas.eval()

# Load transforms
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")

transform = midas_transforms.small_transform

# Open laptop camera
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Convert image
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Transform input
    input_batch = transform(img).to(device)

    # Predict depth
    with torch.no_grad():
        prediction = midas(input_batch)

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()

    # Normalize depth map
    depth_map = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
    depth_map = depth_map.astype('uint8')

    # Show outputs
    cv2.imshow("Original", frame)
    cv2.imshow("Depth Map", depth_map)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()