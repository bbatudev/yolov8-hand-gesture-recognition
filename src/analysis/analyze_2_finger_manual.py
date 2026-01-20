import numpy as np

# 2 parmak işareti için manuel analiz betiği

def analyze_2_finger_manual():
    """2 parmak işareti için manuel olarak anotasyon verilerini analiz eder"""
    
    # Görsellerden anlaşıldığı üzere 2 parmak işaretinde:
    # - İşaret ve orta parmak açık
    # - Başparmak, yüzük parmağı ve serçe parmak kapalı
    
    # MediaPipe el landmark indeksleri
    WRIST = 0
    THUMB_TIP = 4
    INDEX_TIP = 8
    MIDDLE_TIP = 12
    RING_TIP = 16
    PINKY_TIP = 20
    
    # Örnek 1 - Manuel olarak koordinatları çıkartıyoruz
    # Bilek ve parmak uçları koordinatları
    example1 = {
        "wrist": [0.4349, 0.7462],
        "thumb_tip": [0.3746, 0.1565],
        "index_tip": [0.4907, 0.3006],
        "middle_tip": [0.5231, 0.1441],
        "ring_tip": [0.5529, 0.4611],
        "pinky_tip": [0.5478, 0.5687]
    }
    
    # Örnek 2
    example2 = {
        "wrist": [0.5698, 0.7684],
        "thumb_tip": [0.6394, 0.2319],
        "index_tip": [0.4750, 0.3883],
        "middle_tip": [0.4015, 0.2295],
        "ring_tip": [0.5040, 0.5831],
        "pinky_tip": [0.4805, 0.6401]
    }
    
    # Örnek 3
    example3 = {
        "wrist": [0.4683, 0.7768],
        "thumb_tip": [0.3831, 0.3115],
        "index_tip": [0.5178, 0.4446],
        "middle_tip": [0.5611, 0.3254],
        "ring_tip": [0.5204, 0.6535],
        "pinky_tip": [0.5494, 0.6718]
    }
    
    # Örnek 4
    example4 = {
        "wrist": [0.4224, 0.8020],
        "thumb_tip": [0.3261, 0.3669],
        "index_tip": [0.4699, 0.4784],
        "middle_tip": [0.5082, 0.3537],
        "ring_tip": [0.5296, 0.6380],
        "pinky_tip": [0.5404, 0.6928]
    }
    
    # Örnek 5
    example5 = {
        "wrist": [0.4577, 0.7957],
        "thumb_tip": [0.5260, 0.2233],
        "index_tip": [0.3820, 0.3609],
        "middle_tip": [0.3260, 0.2227],
        "ring_tip": [0.3940, 0.5817],
        "pinky_tip": [0.3576, 0.6390]
    }
    
    # Örnek 6
    example6 = {
        "wrist": [0.4228, 0.8882],
        "thumb_tip": [0.4240, 0.3686],
        "index_tip": [0.5525, 0.5125],
        "middle_tip": [0.6270, 0.3679],
        "ring_tip": [0.5855, 0.7616],
        "pinky_tip": [0.6204, 0.7945]
    }
    
    # Örnek 7
    example7 = {
        "wrist": [0.5209, 0.8614],
        "thumb_tip": [0.5582, 0.1445],
        "index_tip": [0.3879, 0.3439],
        "middle_tip": [0.3231, 0.1457],
        "ring_tip": [0.4293, 0.6281],
        "pinky_tip": [0.4480, 0.7257]
    }
    
    # Tüm örnekleri bir listede topla
    examples = [example1, example2, example3, example4, example5, example6, example7]
    
    # Sonuçları saklayacak listeler
    thumb_distances = []
    index_distances = []
    middle_distances = []
    ring_distances = []
    pinky_distances = []
    
    # Her bir örnek için mesafeleri hesapla
    for example in examples:
        wrist = np.array(example["wrist"])
        thumb = np.array(example["thumb_tip"])
        index = np.array(example["index_tip"])
        middle = np.array(example["middle_tip"])
        ring = np.array(example["ring_tip"])
        pinky = np.array(example["pinky_tip"])
        
        # Öklid mesafelerini hesapla
        thumb_dist = np.linalg.norm(thumb - wrist)
        index_dist = np.linalg.norm(index - wrist)
        middle_dist = np.linalg.norm(middle - wrist)
        ring_dist = np.linalg.norm(ring - wrist)
        pinky_dist = np.linalg.norm(pinky - wrist)
        
        # Mesafeleri listelere ekle
        thumb_distances.append(thumb_dist)
        index_distances.append(index_dist)
        middle_distances.append(middle_dist)
        ring_distances.append(ring_dist)
        pinky_distances.append(pinky_dist)
    
    # İstatistikleri göster
    print(f"Toplam {len(examples)} adet 2 parmak örneği analiz edildi.\n")
    
    # İstatistikleri hesapla ve göster
    print("2 PARMAK İŞARETİ ANALİZİ")
    print("=" * 50)
    
    # Her bir parmak için istatistikler
    print("\nBaşparmak (THUMB):")
    print(f"  Min: {min(thumb_distances):.4f}")
    print(f"  Max: {max(thumb_distances):.4f}")
    print(f"  Avg: {np.mean(thumb_distances):.4f}")
    
    print("\nİşaret Parmağı (INDEX):")
    print(f"  Min: {min(index_distances):.4f}")
    print(f"  Max: {max(index_distances):.4f}")
    print(f"  Avg: {np.mean(index_distances):.4f}")
    
    print("\nOrta Parmak (MIDDLE):")
    print(f"  Min: {min(middle_distances):.4f}")
    print(f"  Max: {max(middle_distances):.4f}")
    print(f"  Avg: {np.mean(middle_distances):.4f}")
    
    print("\nYüzük Parmağı (RING):")
    print(f"  Min: {min(ring_distances):.4f}")
    print(f"  Max: {max(ring_distances):.4f}")
    print(f"  Avg: {np.mean(ring_distances):.4f}")
    
    print("\nSerçe Parmak (PINKY):")
    print(f"  Min: {min(pinky_distances):.4f}")
    print(f"  Max: {max(pinky_distances):.4f}")
    print(f"  Avg: {np.mean(pinky_distances):.4f}")
    
    # Her bir örnek için değerleri göster
    print("\nTÜM ÖRNEKLER İÇİN MESAFE DEĞERLERİ:")
    print("=" * 70)
    print("  Örnek  |   Thumb   |   Index   |   Middle  |    Ring   |   Pinky")
    print("-" * 70)
    
    for i in range(len(thumb_distances)):
        print(f"  Örnek {i+1:2d} | {thumb_distances[i]:.4f} | {index_distances[i]:.4f} | {middle_distances[i]:.4f} | {ring_distances[i]:.4f} | {pinky_distances[i]:.4f}")
    
    # Threshold önerileri
    print("\n2 PARMAK İÇİN ÖNERİLEN THRESHOLD DEĞERLERİ:")
    print("=" * 50)
    
    # Ortalama değerlere göre threshold hesapla
    avg_thumb = np.mean(thumb_distances)
    avg_index = np.mean(index_distances)
    avg_middle = np.mean(middle_distances)
    avg_ring = np.mean(ring_distances)
    avg_pinky = np.mean(pinky_distances)
    
    # 2 parmak için:
    # - İşaret ve orta parmak açık (yüksek değer)
    # - Başparmak, yüzük ve serçe kapalı (düşük değer)
    print("2 PARMAK İÇİN:")
    print(f"  index_distance > {avg_index * 0.85:.4f}  (açık)")
    print(f"  middle_distance > {avg_middle * 0.85:.4f}  (açık)")
    print(f"  thumb_distance < {avg_thumb * 1.15:.4f}  (kapalı)")
    print(f"  ring_distance < {avg_ring * 1.15:.4f}  (kapalı)")
    print(f"  pinky_distance < {avg_pinky * 1.15:.4f}  (kapalı)")
    
    # Yuvarlanmış değerler (daha kolay kullanım için)
    print("\nYUVARLANMIŞ THRESHOLD DEĞERLERİ:")
    print(f"  index_distance > {round(avg_index * 0.85, 2)}  (açık)")
    print(f"  middle_distance > {round(avg_middle * 0.85, 2)}  (açık)")
    print(f"  thumb_distance < {round(avg_thumb * 1.15, 2)}  (kapalı)")
    print(f"  ring_distance < {round(avg_ring * 1.15, 2)}  (kapalı)")
    print(f"  pinky_distance < {round(avg_pinky * 1.15, 2)}  (kapalı)")

if __name__ == "__main__":
    analyze_2_finger_manual() 