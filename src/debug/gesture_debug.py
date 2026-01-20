from ultralytics import YOLO
import cv2
import numpy as np

def gesture_classifier_debug(keypoints):
    """Debug versiyonu - detaylı bilgi gösterir"""
    if len(keypoints) < 21:
        print("❌ Yetersiz keypoint:", len(keypoints))
        return "none"
    
    wrist = keypoints[0]
    thumb_tip = keypoints[4]
    index_tip = keypoints[8]
    middle_tip = keypoints[12]
    ring_tip = keypoints[16]
    pinky_tip = keypoints[20]
    palm_length = np.linalg.norm(index_tip - pinky_tip)
    
    print(f"\n🔍 Keypoint Analizi:")
    print(f"   Palm uzunluğu: {palm_length:.3f}")
    print(f"   Bilek: {wrist}")
    print(f"   Başparmak: {thumb_tip}")
    print(f"   İşaret: {index_tip}")
    print(f"   Orta: {middle_tip}")
    print(f"   Yüzük: {ring_tip}")
    print(f"   Serçe: {pinky_tip}")
    
    # Mesafe hesaplamaları
    distances = {
        "thumb": np.linalg.norm(thumb_tip - wrist),
        "index": np.linalg.norm(index_tip - wrist),
        "middle": np.linalg.norm(middle_tip - wrist),
        "ring": np.linalg.norm(ring_tip - wrist),
        "pinky": np.linalg.norm(pinky_tip - wrist)
    }
    
    print(f"📏 Bilek'ten mesafeler:")
    for finger, dist in distances.items():
        print(f"   {finger}: {dist:.3f}")
    
    # Açık parmak analizi
    threshold = 0.5
    open_status = {}
    for finger, dist in distances.items():
        open_status[finger] = dist > threshold * palm_length
        status = "AÇIK" if open_status[finger] else "KAPALI"
        print(f"   {finger}: {status} (eşik: {threshold * palm_length:.3f})")
    
    # Hareket tespiti
    print(f"\n🎯 Hareket Testi:")
    
    # Thumbs Up Test
    thumb_up = thumb_tip[1] < wrist[1]
    print(f"   Thumbs Up - Başparmak yukarıda: {thumb_up}")
    
    # Fist Test
    all_close = all(d < 0.35 for d in distances.values())
    print(f"   Fist - Tüm parmaklar yakın: {all_close}")
    
    # Rock/Bozkurt Test
    rock_fingers = open_status["index"] and open_status["pinky"]
    print(f"   Rock/Bozkurt - İşaret ve serçe açık: {rock_fingers}")
    
    return "debug_complete"

def main_debug():
    """Debug modu ana fonksiyonu"""
    model = YOLO('runs/pose/train/weights/best.pt')
    cap = cv2.VideoCapture(0)
    
    print("🐛 DEBUG MODU - Detaylı analiz")
    print("SPACE tuşu: Anlık analiz")
    print("'q' tuşu: Çıkış")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Görüntü kalitesini artır
        frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=30)
        
        # YOLO ile keypoint tespiti
        results = model(frame, conf=0.3, imgsz=640, verbose=False)
        
        # Keypoint'leri çiz
        annotated_frame = results[0].plot() if results else frame
        
        # Bilgi ekle
        cv2.putText(annotated_frame, "DEBUG MODE - SPACE: Analyze", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        cv2.imshow('🐛 Debug Modu', annotated_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):  # SPACE tuşu
            print("\n" + "="*50)
            print("📸 ANLIK ANALİZ")
            print("="*50)
            
            for result in results:
                if result.keypoints is not None:
                    for i, keypoint in enumerate(result.keypoints.data):
                        print(f"\n🖐️ El #{i+1}:")
                        kpts = keypoint.cpu().numpy()
                        
                        if len(kpts) >= 21:
                            keypoints_2d = kpts[:21, :2]
                            gesture = gesture_classifier_debug(keypoints_2d)
                        else:
                            print(f"❌ Eksik keypoint: {len(kpts)}/21")
            
            if not results or not results[0].keypoints:
                print("❌ Hiç el tespit edilmedi!")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main_debug() 