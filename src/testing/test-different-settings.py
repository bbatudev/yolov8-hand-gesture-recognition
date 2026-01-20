from ultralytics import YOLO
import cv2

# Load the model
model = YOLO('runs/pose/train/weights/best.pt')

# Test different confidence levels
confidence_levels = [0.3, 0.5, 0.7]
image_sizes = [416, 640, 832]

print("Farklı ayarları test edelim:")
print("1. Confidence 0.3, Size 640 (Daha hassas)")
print("2. Confidence 0.5, Size 640 (Orta)")  
print("3. Confidence 0.7, Size 640 (Daha katı)")
print("4. Confidence 0.5, Size 832 (Yüksek çözünürlük)")

choice = input("Hangi ayarı test etmek istiyorsunuz? (1-4): ")

if choice == "1":
    conf, size = 0.3, 640
elif choice == "2":
    conf, size = 0.5, 640
elif choice == "3":
    conf, size = 0.7, 640
elif choice == "4":
    conf, size = 0.5, 832
else:
    conf, size = 0.5, 640

print(f"Test ediliyor: confidence={conf}, image_size={size}")
print("Çıkmak için 'q' tuşuna basın")

# Run with selected settings
model.predict(source=0, show=True, save=True, conf=conf, imgsz=size, 
              project='runs/pose/output', name=f'test_conf{conf}_size{size}') 