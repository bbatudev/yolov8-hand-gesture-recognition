from ultralytics import YOLO
import cv2

# Load the model
model = YOLO('runs/pose/train/weights/best.pt')

# Initialize webcam with better settings
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Improve image quality
    frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=30)  # Increase brightness and contrast
    
    # Run inference
    results = model(frame, show=True, conf=0.3, imgsz=640)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows() 