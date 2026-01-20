# Anotasyon verilerini basitçe inceleme betiği

def parse_annotation(annotation_line):
    """Tek bir anotasyon satırını ayrıştırır ve keypoint'leri çıkarır"""
    parts = annotation_line.split()
    
    print(f"Toplam parça sayısı: {len(parts)}")
    print(f"İlk 7 parça: {parts[:7]}")  # İlk 7 parça (bbox ve class bilgisi)
    
    # Keypoint'leri çıkar - YOLO formatı
    # Format: class x_center y_center width height x1 y1 conf1 x2 y2 conf2 ...
    keypoints = []
    keypoint_count = 0
    
    # Parmak başlangıcı indeks 7'den başlıyor 
    i = 7
    while i + 2 < len(parts):
        try:
            x = float(parts[i])
            y = float(parts[i+1])
            conf = parts[i+2]
            keypoints.append((x, y, conf))
            i += 3
            keypoint_count += 1
            if keypoint_count >= 21:  # El için 21 keypoint yeterli
                break
        except:
            print(f"Hata: i={i}, parça={parts[i:i+3]}")
            break
    
    print(f"Toplam bulunan keypoint sayısı: {keypoint_count}")
    
    if keypoint_count >= 21:
        # Parmak uç noktaları (keypoint indeksleri)
        WRIST = 0
        THUMB_TIP = 4
        INDEX_TIP = 8
        MIDDLE_TIP = 12
        RING_TIP = 16
        PINKY_TIP = 20
        
        print("\nPARMAK UÇLARI:")
        print(f"  Bilek (Wrist):       {keypoints[WRIST]}")
        print(f"  Başparmak (Thumb):   {keypoints[THUMB_TIP]}")
        print(f"  İşaret (Index):      {keypoints[INDEX_TIP]}")
        print(f"  Orta (Middle):       {keypoints[MIDDLE_TIP]}")
        print(f"  Yüzük (Ring):        {keypoints[RING_TIP]}")
        print(f"  Serçe (Pinky):       {keypoints[PINKY_TIP]}")
    
    return keypoints

def analyze_annotation_data():
    # 2 parmak verisi örneği
    annotation_example = "0 0.4799107142857143 0.44419642857142855 0.3080357142857143 0.6919642857142857 0.4349086880683899 0.746199369430542 2.0 0.38348883390426636 0.6734180450439453 2.0 0.3833140730857849 0.579542875289917 2.0 0.46602076292037964 0.5180388689041138 2.0 0.5360437631607056 0.4764414429664612 2.0 0.3970489799976349 0.4315161406993866 2.0 0.38482189178466797 0.30293846130371094 2.0 0.3793356120586395 0.22434936463832855 2.0 0.3746225833892822 0.15652981400489807 2.0 0.4687720835208893 0.4407086670398712 2.0 0.49072781205177307 0.3005507290363312 2.0 0.5084057450294495 0.21301685273647308 2.0 0.5230821371078491 0.14412477612495422 2.0 0.5254405736923218 0.4887368679046631 2.0 0.565361499786377 0.4133090078830719 2.0 0.5604270696640015 0.4367598295211792 2.0 0.5528956055641174 0.46111369132995605 2.0 0.5678080320358276 0.5562065839767456 2.0 0.5911118984222412 0.5141493082046509 2.0 0.5687918663024902 0.540934145450592 2.0 0.5478276610374451 0.5687034130096436 2.0"
    
    print("ANOTASYON ANALİZİ")
    print("=" * 50)
    keypoints = parse_annotation(annotation_example)
    
    print("\nAnalizin sonucu: Anotasyon başarıyla parse edildi!" if len(keypoints) >= 21 else "\nAnalizin sonucu: Anotasyon parse edilemedi!")

if __name__ == "__main__":
    analyze_annotation_data() 