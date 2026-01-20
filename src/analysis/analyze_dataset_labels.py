import os
import numpy as np

def read_yolo_keypoints(label_file):
    """YOLO formatındaki keypoint dosyasını okur"""
    try:
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        keypoints_data = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:  # class + bbox + keypoints
                # Format: class x_center y_center width height kpt1_x kpt1_y kpt1_v ... kpt21_x kpt21_y kpt21_v
                class_id = int(parts[0])
                bbox = [float(x) for x in parts[1:5]]
                
                # Keypoints (21 points, 3 values each: x, y, visibility)
                keypoints = []
                for i in range(5, min(len(parts), 5 + 21*3), 3):
                    if i+2 < len(parts):
                        x = float(parts[i])
                        y = float(parts[i+1])
                        v = float(parts[i+2])
                        keypoints.append([x, y, v])
                
                keypoints_data.append({
                    'class': class_id,
                    'bbox': bbox,
                    'keypoints': keypoints
                })
        
        return keypoints_data
    except:
        return None

def analyze_fist_patterns():
    """Yumruk patternlerini analiz eder"""
    # Düzeltilmiş path
    dataset_path = r"C:\Users\batuf\Desktop\deney\hand_keypoint_dataset_26k\labels\train"
    
    print("🔍 Dataset Anotasyon Analizi")
    print(f"Dizin: {dataset_path}")
    
    if not os.path.exists(dataset_path):
        print("❌ Dataset dizini bulunamadı!")
        print("Mevcut dizinleri kontrol edelim:")
        
        # Alternatif lokasyonları kontrol et
        possible_paths = [
            r"C:\Users\batuf\Desktop\deney",
            r"C:\Users\batuf\Desktop\deney\hand_keypoint_dataset_26k",
            r"C:\Users\batuf\Desktop\deney\hand_keypoint_dataset_26k\labels",
            r"../deney/hand_keypoint_dataset_26k/labels/train",
            r"../../deney/hand_keypoint_dataset_26k/labels/train"
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                print(f"✅ Bulunan: {path}")
                try:
                    contents = os.listdir(path)[:5]  # İlk 5 öğe
                    print(f"   İçerik: {contents}")
                except:
                    pass
            else:
                print(f"❌ Yok: {path}")
        return
    
    # Label dosyalarını listele
    label_files = [f for f in os.listdir(dataset_path) if f.endswith('.txt')]
    print(f"📁 Toplam label dosyası: {len(label_files)}")
    
    if len(label_files) == 0:
        print("❌ Hiç label dosyası bulunamadı!")
        return
    
    # İlk birkaç dosyayı analiz et
    print("\n📊 Örnek Anotasyon Analizi:")
    
    fist_samples = []
    
    for i, filename in enumerate(label_files[:100]):  # İlk 100 dosya
        filepath = os.path.join(dataset_path, filename)
        data = read_yolo_keypoints(filepath)
        
        if data:
            for hand_data in data:
                keypoints = hand_data['keypoints']
                
                if len(keypoints) >= 21:
                    # Yumruk paterni ara
                    # Bilek = keypoint 0, Parmak uçları = 4,8,12,16,20
                    wrist = np.array(keypoints[0][:2])
                    tips = [np.array(keypoints[idx][:2]) for idx in [4,8,12,16,20]]
                    
                    # Mesafeleri hesapla
                    distances = [np.linalg.norm(tip - wrist) for tip in tips]
                    avg_distance = np.mean(distances)
                    max_distance = max(distances)
                    
                    # Yumruk kriteri: tüm parmaklar bileğe yakın
                    if max_distance < 0.15 and avg_distance < 0.12:  # Normalized coordinates
                        fist_samples.append({
                            'filename': filename,
                            'keypoints': keypoints,
                            'distances': distances,
                            'avg_dist': avg_distance
                        })
                        
                        print(f"\n🥊 Potansiyel YUMRUK bulundu: {filename}")
                        print(f"   Mesafeler: {[f'{d:.3f}' for d in distances]}")
                        print(f"   Ortalama: {avg_distance:.3f}")
                        
                        # İlk 3 yumruk örneğini detaylandır
                        if len(fist_samples) <= 3:
                            print(f"   Keypoints:")
                            keypoint_names = ["Bilek", "Başp_1", "Başp_2", "Başp_3", "Başp_ucu",
                                            "İşar_1", "İşar_2", "İşar_3", "İşar_ucu",
                                            "Orta_1", "Orta_2", "Orta_3", "Orta_ucu",
                                            "Yüzük_1", "Yüzük_2", "Yüzük_3", "Yüzük_ucu",
                                            "Serçe_1", "Serçe_2", "Serçe_3", "Serçe_ucu"]
                            
                            for j, (kp, name) in enumerate(zip(keypoints[:21], keypoint_names)):
                                print(f"     {j:2d}. {name:10}: [{kp[0]:.3f}, {kp[1]:.3f}, {kp[2]:.1f}]")
        
        if len(fist_samples) >= 10:  # Yeterli örnek topladık
            break
    
    print(f"\n📈 YUMRUK ANALİZ SONUÇLARI:")
    print(f"   Toplam yumruk örneği: {len(fist_samples)}")
    
    if fist_samples:
        all_distances = [sample['avg_dist'] for sample in fist_samples]
        print(f"   Ortalama mesafe aralığı: {min(all_distances):.3f} - {max(all_distances):.3f}")
        print(f"   Önerilen eşik değeri: {max(all_distances) * 1.2:.3f}")
        
        # En iyi yumruk örneğini göster
        best_fist = min(fist_samples, key=lambda x: x['avg_dist'])
        print(f"\n🏆 EN İYİ YUMRUK ÖRNEĞİ: {best_fist['filename']}")
        print(f"   Ortalama mesafe: {best_fist['avg_dist']:.3f}")
        print(f"   Parmak mesafeleri: {[f'{d:.3f}' for d in best_fist['distances']]}")

if __name__ == "__main__":
    analyze_fist_patterns() 