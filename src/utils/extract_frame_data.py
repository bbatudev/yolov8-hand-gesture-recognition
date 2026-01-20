from ultralytics import YOLO
import cv2
import numpy as np

def analyze_specific_frames():
    """Belirli framelerdeki koordinatları analiz eder"""
    model = YOLO('runs/pose/train/weights/best.pt')
    
    # Webcam başlat
    cap = cv2.VideoCapture(0)
    
    frame_count = 0
    target_frames = [7, 8, 10, 11, 13, 14]  # Yumruk frameleri
    
    print("🔍 Frame Koordinat Analizi")
    print(f"Hedef frameler: {target_frames}")
    print("Yumruk sıkın ve bekleyin...")
    print("'s' = kaydet, 'q' = çıkış")
    
    saved_data = {}
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # YOLO ile keypoint tespiti
        results = model(frame, conf=0.3, imgsz=640, verbose=False)
        
        # Frame numarasını göster
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Hedef frame ise özel işaretle
        if frame_count in target_frames:
            cv2.putText(frame, f"HEDEF FRAME!", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        
        # Keypoint'leri çiz
        annotated_frame = results[0].plot() if results else frame
        cv2.imshow('Frame Analizi', annotated_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and frame_count in target_frames:
            # Koordinatları kaydet
            print(f"\n📊 FRAME {frame_count} ANALİZİ:")
            
            for result in results:
                if result.keypoints is not None:
                    for i, keypoint in enumerate(result.keypoints.data):
                        kpts = keypoint.cpu().numpy()
                        
                        if len(kpts) >= 21:
                            keypoints_2d = kpts[:21, :2]
                            
                            print(f"🖐️ El #{i+1} Koordinatları:")
                            keypoint_names = [
                                "Bilek", "Başparmak_1", "Başparmak_2", "Başparmak_3", "Başparmak_ucu",
                                "İşaret_1", "İşaret_2", "İşaret_3", "İşaret_ucu",
                                "Orta_1", "Orta_2", "Orta_3", "Orta_ucu",
                                "Yüzük_1", "Yüzük_2", "Yüzük_3", "Yüzük_ucu",
                                "Serçe_1", "Serçe_2", "Serçe_3", "Serçe_ucu"
                            ]
                            
                            for j, (x, y) in enumerate(keypoints_2d):
                                print(f"   {j:2d}. {keypoint_names[j]:15}: [{x:6.1f}, {y:6.1f}]")
                            
                            # Yumruk analizi
                            wrist = keypoints_2d[0]
                            tips = [keypoints_2d[4], keypoints_2d[8], keypoints_2d[12], keypoints_2d[16], keypoints_2d[20]]
                            
                            distances = []
                            for tip in tips:
                                dist = np.linalg.norm(tip - wrist)
                                distances.append(dist)
                            
                            print(f"\n📏 Bilek'ten mesafeler:")
                            finger_names = ["Başparmak", "İşaret", "Orta", "Yüzük", "Serçe"]
                            for name, dist in zip(finger_names, distances):
                                print(f"   {name}: {dist:.2f}")
                            
                            print(f"   Ortalama mesafe: {np.mean(distances):.2f}")
                            print(f"   Max mesafe: {max(distances):.2f}")
                            print(f"   Min mesafe: {min(distances):.2f}")
                            
                            # Kaydet
                            saved_data[frame_count] = {
                                'keypoints': keypoints_2d.tolist(),
                                'distances': distances
                            }
                            
                            print(f"✅ Frame {frame_count} kaydedildi!")
            
            if not results or not results[0].keypoints:
                print(f"❌ Frame {frame_count}: El tespit edilmedi!")
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Özet rapor
    print("\n" + "="*50)
    print("📊 YUMRUK ANALİZ RAPORU")
    print("="*50)
    
    for frame_num, data in saved_data.items():
        print(f"\nFrame {frame_num}:")
        distances = data['distances']
        print(f"  Mesafeler: {[f'{d:.1f}' for d in distances]}")
        print(f"  Ortalama: {np.mean(distances):.2f}")

if __name__ == "__main__":
    analyze_specific_frames() 