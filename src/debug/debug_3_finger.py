from ultralytics import YOLO
import cv2
import numpy as np

def debug_3_finger_detection(keypoints):
    """3 parmak tespiti için debug bilgileri"""
    if len(keypoints) < 21:
        return None
    
    # Normalize et (koordinat sistemi düzeltmesi)
    frame_width = 1280
    frame_height = 720
    
    normalized_keypoints = keypoints.copy()
    normalized_keypoints[:, 0] = keypoints[:, 0] / frame_width
    normalized_keypoints[:, 1] = keypoints[:, 1] / frame_height
    
    wrist = normalized_keypoints[0]
    thumb_tip = normalized_keypoints[4]
    index_tip = normalized_keypoints[8] 
    middle_tip = normalized_keypoints[12]
    ring_tip = normalized_keypoints[16]
    pinky_tip = normalized_keypoints[20]
    
    # Mesafe hesaplamaları
    thumb_distance = np.linalg.norm(thumb_tip - wrist)
    index_distance = np.linalg.norm(index_tip - wrist)
    middle_distance = np.linalg.norm(middle_tip - wrist)
    ring_distance = np.linalg.norm(ring_tip - wrist)
    pinky_distance = np.linalg.norm(pinky_tip - wrist)
    
    print(f"\n🖖 3 PARMAK DEBUG:")
    print(f"   Thumb : {thumb_distance:.3f} (Beklenen: < 0.273)")
    print(f"   Index : {index_distance:.3f} (Beklenen: > 0.398)")
    print(f"   Middle: {middle_distance:.3f} (Beklenen: > 0.398)")
    print(f"   Ring  : {ring_distance:.3f} (Beklenen: > 0.398)")
    print(f"   Pinky : {pinky_distance:.3f} (Beklenen: < 0.277)")
    
    # PINKY sistemi kontrolü
    pinky_check = pinky_distance < 0.277
    thumb_check = thumb_distance < 0.273
    index_check = index_distance > 0.398
    middle_check = middle_distance > 0.398
    ring_check = ring_distance > 0.398
    
    print(f"\n🎯 PINKY SİSTEM KONTROLÜ:")
    print(f"   Pinky kapalı: {pinky_check} ({pinky_distance:.3f} < 0.277)")
    print(f"   Thumb kapalı: {thumb_check} ({thumb_distance:.3f} < 0.273)")
    print(f"   Index açık  : {index_check} ({index_distance:.3f} > 0.398)")
    print(f"   Middle açık : {middle_check} ({middle_distance:.3f} > 0.398)")
    print(f"   Ring açık   : {ring_check} ({ring_distance:.3f} > 0.398)")
    
    pinky_system_3 = (pinky_check and thumb_check and index_check and middle_check and ring_check)
    print(f"   ✅ PINKY Sistemi 3 tespit: {pinky_system_3}")
    
    # FALLBACK sistemi kontrolü
    thumb_open = thumb_distance > 0.35
    index_open = index_distance > 0.35  
    middle_open = middle_distance > 0.35
    ring_open = ring_distance > 0.35
    pinky_open = pinky_distance > 0.35
    
    main_fingers_open = index_open and middle_open and ring_open
    fallback_3 = main_fingers_open and not thumb_open and not pinky_open
    
    print(f"\n🔄 FALLBACK SİSTEM KONTROLÜ:")
    print(f"   Ana 3 açık  : {main_fingers_open} (I:{index_open}, M:{middle_open}, R:{ring_open})")
    print(f"   Thumb kapalı: {not thumb_open} ({thumb_distance:.3f} <= 0.35)")
    print(f"   Pinky kapalı: {not pinky_open} ({pinky_distance:.3f} <= 0.35)")
    print(f"   ✅ FALLBACK 3 tespit: {fallback_3}")
    
    # Önerilen threshold'lar
    print(f"\n💡 ÖNERİLER:")
    if not pinky_system_3 and not fallback_3:
        if not pinky_check:
            print(f"   - Pinky threshold yükselt: {pinky_distance:.3f} için > {pinky_distance + 0.02:.3f}")
        if not thumb_check:
            print(f"   - Thumb threshold yükselt: {thumb_distance:.3f} için > {thumb_distance + 0.02:.3f}")
        if not (index_check and middle_check and ring_check):
            min_required = min(index_distance, middle_distance, ring_distance)
            print(f"   - İMR threshold düşür: {min_required:.3f} için < {min_required - 0.02:.3f}")
    
    return {
        'pinky_system': pinky_system_3,
        'fallback_system': fallback_3,
        'distances': [thumb_distance, index_distance, middle_distance, ring_distance, pinky_distance]
    }

def main():
    """Debug uygulaması"""
    model = YOLO('runs/pose/train/weights/best.pt')
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    print("🧪 3 PARMAK DEBUG MOD")
    print("=" * 50)
    print("3 parmak (başparmak+serçe kapalı, orta 3 açık) yapın ve 'd' tuşuna basın")
    print("'q' çıkış")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model(frame, conf=0.5, imgsz=640, verbose=False)
        
        # Görüntüyü göster
        annotated_frame = results[0].plot() if results else frame
        cv2.putText(annotated_frame, "3 parmak yapin ve 'd' basin", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('3 Parmak Debug', annotated_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            # Debug analizi
            for result in results:
                if result.keypoints is not None:
                    for keypoint in result.keypoints.data:
                        kpts = keypoint.cpu().numpy()
                        if len(kpts) >= 21:
                            keypoints_2d = kpts[:21, :2]
                            debug_3_finger_detection(keypoints_2d)
                            print("\n" + "="*50)
                            break
                    break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main() 