from ultralytics import YOLO
import cv2
import numpy as np

def count_open_fingers(keypoints, threshold=0.5):
    """Açık parmakları sayar"""
    wrist = keypoints[0]
    tips = [keypoints[4], keypoints[8], keypoints[12], keypoints[16], keypoints[20]]
    palm_length = np.linalg.norm(keypoints[8] - keypoints[20])
    open_fingers = []
    for i, tip in enumerate(tips):
        distance = np.linalg.norm(tip - wrist)
        if distance > threshold * palm_length:
            open_fingers.append(i)  # 0:Thumb, 1:Index, 2:Middle, 3:Ring, 4:Pinky
    return open_fingers
 
def gesture_classifier(keypoints):
    """El hareketlerini sınıflandırır - GELİŞTİRİLMİŞ VERSİYON"""
    if len(keypoints) < 21:
        return "none"
    
    # Normalize et (koordinat sistemi düzeltmesi)
    frame_width = 1280  # Webcam genişliği
    frame_height = 720  # Webcam yüksekliği
    
    # Keypoints'leri normalize et
    normalized_keypoints = keypoints.copy()
    normalized_keypoints[:, 0] = keypoints[:, 0] / frame_width  # X koordinatları
    normalized_keypoints[:, 1] = keypoints[:, 1] / frame_height  # Y koordinatları
    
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
    
    all_distances = [thumb_distance, index_distance, middle_distance, ring_distance, pinky_distance]
    other_distances = [index_distance, middle_distance, ring_distance, pinky_distance]
    
    max_distance = max(all_distances)
    avg_distance = np.mean(all_distances)
    others_avg = np.mean(other_distances)
    
    # Y koordinat farkları (thumb pozisyonu) - DAHA HASSAS
    thumb_y_diff = thumb_tip[1] - wrist[1]
    
    # ÖNCELİK 0: ÜÇ PARMAK TESPİTİ - ÖZEL KONTROL
    # Anotasyon verilerine göre optimize edilmiş 3 parmak tespiti
    def is_three_fingers_gesture(keypoints_norm):
        # Parmak uçları
        thumb_tip = keypoints_norm[4]
        index_tip = keypoints_norm[8]
        middle_tip = keypoints_norm[12]
        ring_tip = keypoints_norm[16]
        pinky_tip = keypoints_norm[20]
        
        # Bilek
        wrist = keypoints_norm[0]
        
        # Orta eklemler
        index_pip = keypoints_norm[6]
        middle_pip = keypoints_norm[10]
        ring_pip = keypoints_norm[14]
        pinky_pip = keypoints_norm[18]
        
        # Mesafeler
        thumb_wrist_dist = np.linalg.norm(thumb_tip - wrist)
        index_wrist_dist = np.linalg.norm(index_tip - wrist)
        middle_wrist_dist = np.linalg.norm(middle_tip - wrist)
        ring_wrist_dist = np.linalg.norm(ring_tip - wrist)
        pinky_wrist_dist = np.linalg.norm(pinky_tip - wrist)
        
        # Parmakların Y pozisyonları (ekranda yukarı = düşük değer)
        index_y = index_tip[1]
        middle_y = middle_tip[1]
        ring_y = ring_tip[1]
        pinky_y = pinky_tip[1]
        thumb_y = thumb_tip[1]
        wrist_y = wrist[1]
        
        # Parmakların X pozisyonları
        index_x = index_tip[0]
        middle_x = middle_tip[0]
        ring_x = ring_tip[0]
        pinky_x = pinky_tip[0]
        
        # 3 parmak işaretinin özellikleri:
        # 1. İşaret, orta ve yüzük parmakları açık (yukarı doğru)
        # 2. Başparmak ve serçe parmak kapalı
        # 3. Açık parmaklar benzer y seviyesinde
        
        # Parmakların açık/kapalı durumu - threshold değerleri düşürüldü
        index_open = index_wrist_dist > 0.20 and index_y < wrist_y - 0.03
        middle_open = middle_wrist_dist > 0.20 and middle_y < wrist_y - 0.03
        ring_open = ring_wrist_dist > 0.20 and ring_y < wrist_y - 0.03
        
        # Başparmak ve serçe parmak kapalı - threshold değerleri artırıldı
        thumb_closed = thumb_wrist_dist < 0.37 or thumb_y > wrist_y - 0.05
        pinky_closed = pinky_wrist_dist < 0.42 or pinky_y > wrist_y - 0.05
        
        # Açık parmakların y pozisyonları benzer olmalı
        y_diff_threshold = 0.15  # Threshold azaltıldı - daha yakın olmalı
        y_positions_similar = (
            abs(index_y - middle_y) < y_diff_threshold and
            abs(middle_y - ring_y) < y_diff_threshold and
            abs(index_y - ring_y) < y_diff_threshold
        )
        
        # Parmaklar arası X mesafesi kontrolü (yan yana olma durumu)
        # Parmakaların X ekseni boyunca çok uzak olmaması gerekiyor
        x_distance_close = (
            abs(index_x - middle_x) < 0.12 and
            abs(middle_x - ring_x) < 0.12 and
            abs(index_x - ring_x) < 0.22  # İşaret ve yüzük parmağı arası biraz daha geniş olabilir
        )
        
        # ÖNEMLİ: Serçe parmak pozisyonu kontrolü - 3 ve 4 parmak arasındaki en önemli fark
        # Serçe parmak, diğer parmak uçlarından daha aşağıda olmalı
        pinky_below_others = (
            pinky_y > index_y + 0.05 and
            pinky_y > middle_y + 0.05 and
            pinky_y > ring_y + 0.05
        )
        
        # Serçe parmak, yüzük parmağından daha yakın olmalı (kapalı)
        pinky_closer_than_ring = pinky_wrist_dist < ring_wrist_dist
        
        # Üç parmak açık, diğerleri kapalı ve pozisyonlar uygun
        # VEYA serçe parmak belirgin şekilde aşağıda/kapalı
        return ((index_open and middle_open and ring_open and 
                thumb_closed and pinky_closed and 
                y_positions_similar and x_distance_close) or
                (index_open and middle_open and ring_open and
                 pinky_below_others))
    
    # ÖNCELİK 0.5: İKİ PARMAK TESPİTİ - ÖZEL KONTROL
    # Anotasyon verilerine göre optimize edilmiş 2 parmak tespiti
    def is_two_fingers_gesture(keypoints_norm):
        # Parmak uçları
        thumb_tip = keypoints_norm[4]
        index_tip = keypoints_norm[8]
        middle_tip = keypoints_norm[12]
        ring_tip = keypoints_norm[16]
        pinky_tip = keypoints_norm[20]
        
        # Bilek
        wrist = keypoints_norm[0]
        
        # Orta eklemler
        index_pip = keypoints_norm[6]
        middle_pip = keypoints_norm[10]
        ring_pip = keypoints_norm[14]
        
        # Mesafeler
        thumb_wrist_dist = np.linalg.norm(thumb_tip - wrist)
        index_wrist_dist = np.linalg.norm(index_tip - wrist)
        middle_wrist_dist = np.linalg.norm(middle_tip - wrist)
        ring_wrist_dist = np.linalg.norm(ring_tip - wrist)
        pinky_wrist_dist = np.linalg.norm(pinky_tip - wrist)
        
        # Parmakların Y pozisyonları (ekranda yukarı = düşük değer)
        index_y = index_tip[1]
        middle_y = middle_tip[1]
        ring_y = ring_tip[1]
        pinky_y = pinky_tip[1]
        thumb_y = thumb_tip[1]
        wrist_y = wrist[1]
        
        # Parmakların X pozisyonları
        index_x = index_tip[0]
        middle_x = middle_tip[0]
        
        # 2 parmak işaretinin özellikleri:
        # 1. İşaret ve orta parmaklar açık (yukarı doğru)
        # 2. Yüzük parmak, başparmak ve serçe parmak kapalı
        # 3. İşaret ve orta parmak benzer y seviyesinde
        
        # İşaret ve orta parmaklar açık
        index_open = index_wrist_dist > 0.20 and index_y < wrist_y - 0.03
        middle_open = middle_wrist_dist > 0.20 and middle_y < wrist_y - 0.03
        
        # Diğer parmaklar kapalı
        ring_closed = ring_wrist_dist < 0.25 or ring_y > middle_y + 0.05
        thumb_closed = thumb_wrist_dist < 0.37 or thumb_y > wrist_y - 0.05
        pinky_closed = pinky_wrist_dist < 0.42 or pinky_y > wrist_y - 0.05
        
        # İşaret ve orta parmak y pozisyonları benzer olmalı
        y_diff_threshold = 0.15
        y_positions_similar = abs(index_y - middle_y) < y_diff_threshold
        
        # İşaret ve orta parmak x mesafesi yakın olmalı
        x_distance_close = abs(index_x - middle_x) < 0.15
        
        # İşaret ve orta parmak açık, diğerleri kapalı
        return (index_open and middle_open and 
                ring_closed and thumb_closed and pinky_closed and 
                y_positions_similar and x_distance_close)
    
    # ÖNCELİK 0.25: BİR PARMAK TESPİTİ - ÖZEL KONTROL
    # Anotasyon verilerine göre optimize edilmiş 1 parmak tespiti
    def is_one_finger_gesture(keypoints_norm):
        """Bir parmak işareti tespit fonksiyonu - DAHA ESNEK VERSİYON"""
        # Temel noktalar
        wrist = keypoints_norm[0]
        thumb_tip = keypoints_norm[4]
        index_tip = keypoints_norm[8]
        index_pip = keypoints_norm[6]
        middle_tip = keypoints_norm[12]
        ring_tip = keypoints_norm[16]
        pinky_tip = keypoints_norm[20]
        
        # TEMEL MESAFE KONTROLÜ - daha esnek
        index_dist = np.linalg.norm(index_tip - wrist)
        index_extended = index_dist > 0.12  # Daha düşük threshold
        
        # İŞARET PARMAĞI KONTROLÜ
        other_tips = [middle_tip, ring_tip, pinky_tip, thumb_tip]
        height_ok = check_finger_height_difference(index_tip, other_tips, wrist)
        
        # Diğer parmakların kontrolü - daha esnek
        others_closed = check_other_fingers_closed(keypoints_norm)
        
        # Yön kontrolü - daha esnek
        direction_vector = index_tip - wrist
        pointing_up = direction_vector[1] < -0.1  # Yukarı yönlü olması yeterli
        
        # İşaret parmağı diğerlerinden uzun mu?
        other_lengths = [
            np.linalg.norm(tip - wrist) for tip in [middle_tip, ring_tip, pinky_tip, thumb_tip]
        ]
        is_longest = index_dist > max(other_lengths) * 0.8  # %80 oranında uzun olması yeterli
        
        # EKSTRA KONTROLLER - daha esnek
        # İki parmak işaretinden ayırt etme
        not_two_fingers = not (
            np.linalg.norm(middle_tip - wrist) > index_dist * 0.8 and  # %80 oranında
            abs(index_tip[1] - middle_tip[1]) < 0.1  # Daha geniş tolerans
        )
        
        # FİNAL KARAR - Daha esnek kombinasyon
        basic_conditions = (
            index_extended and  # İşaret parmağı açık
            others_closed and  # Diğerleri çoğunlukla kapalı
            (height_ok or is_longest)  # Ya yukarıda ya da en uzun
        )
        
        # En az birinin sağlanması yeterli
        position_conditions = [
            pointing_up,        # Yukarı doğru
            height_ok,         # Yükseklik uygun
            is_longest         # En uzun parmak
        ]
        
        return (
            basic_conditions and
            not_two_fingers and
            sum(position_conditions) >= 1  # En az biri sağlanmalı
        )
    
    # 3 parmak özel kontrolü - daha yüksek öncelikli
    if is_three_fingers_gesture(normalized_keypoints):
        return "3"
    
    # 1 parmak özel kontrolü
    if is_one_finger_gesture(normalized_keypoints):
        return "1"
    
    # 2 parmak özel kontrolü
    if is_two_fingers_gesture(normalized_keypoints):
        return "2"
    
    # EKSTRA: Dört parmak vs üç parmak ayrımı için özel kontrol
    # Eğer 4 parmak gibi görünüyorsa ama serçe parmak belirgin şekilde kapalıysa, 3 parmaktır
    def is_three_not_four(keypoints_norm):
        # Parmak uçları
        index_tip = keypoints_norm[8]
        middle_tip = keypoints_norm[12]
        ring_tip = keypoints_norm[16]
        pinky_tip = keypoints_norm[20]
        wrist = keypoints_norm[0]
        
        # Y pozisyonları
        index_y = index_tip[1]
        middle_y = middle_tip[1]
        ring_y = ring_tip[1]
        pinky_y = pinky_tip[1]
        wrist_y = wrist[1]
        
        # Mesafeler
        index_dist = np.linalg.norm(index_tip - wrist)
        middle_dist = np.linalg.norm(middle_tip - wrist)
        ring_dist = np.linalg.norm(ring_tip - wrist)
        pinky_dist = np.linalg.norm(pinky_tip - wrist)
        
        # Ana 3 parmak açık
        main_fingers_open = (
            index_dist > 0.20 and middle_dist > 0.20 and ring_dist > 0.20 and
            index_y < wrist_y and middle_y < wrist_y and ring_y < wrist_y
        )
        
        # Serçe parmak diğerlerinden belirgin şekilde farklı
        pinky_different = (
            # Serçe parmak diğerlerinden daha aşağıda
            (pinky_y > index_y + 0.05 and pinky_y > middle_y + 0.05 and pinky_y > ring_y + 0.05) or
            # Serçe parmak diğerlerinden daha kısa
            (pinky_dist < index_dist * 0.7 and pinky_dist < middle_dist * 0.7 and pinky_dist < ring_dist * 0.7)
        )
        
        return main_fingers_open and pinky_different
    
    # Eğer 4 parmak gibi görünüyorsa ama aslında 3 parmaksa
    if is_three_not_four(normalized_keypoints):
        return "3"
    
    # ÖZEL ROCK İŞARETİ TESPİTİ
    # Rock işareti: İşaret ve serçe parmaklar açık, diğerleri kapalı
    def is_rock_gesture(keypoints_norm):
        """
        Rock (Metal) işareti tespit fonksiyonu
        
        Rock işaretinin özellikleri:
        - İşaret parmağı yukarı açık
        - Serçe parmağı yukarı açık  
        - Orta parmak kapalı/aşağıda
        - Yüzük parmağı kapalı/aşağıda
        - Başparmak genellikle kapalı veya açık olabilir
        - İşaret ve serçe arasında mesafe olmalı (açılma)
        """
        
        # ============================================================================
        # 1. PARMAK NOKTALARI - MediaPipe 21 keypoint sistemi
        # ============================================================================
        thumb_tip = keypoints_norm[4]    # Başparmak ucu (keypoint 4)
        index_tip = keypoints_norm[8]    # İşaret parmağı ucu (keypoint 8) 
        middle_tip = keypoints_norm[12]  # Orta parmak ucu (keypoint 12)
        ring_tip = keypoints_norm[16]    # Yüzük parmağı ucu (keypoint 16)
        pinky_tip = keypoints_norm[20]   # Serçe parmağı ucu (keypoint 20)
        
        # Bilek merkez noktası (referans nokta)
        wrist = keypoints_norm[0]        # Bilek merkezi (keypoint 0)
        
        # ============================================================================
        # 2. MESAFE HESAPLAMALARI - Her parmak ucunun bilekten uzaklığı
        # ============================================================================
        # Euclidean mesafe formülü: sqrt((x2-x1)² + (y2-y1)²)
        # Normalize edilmiş koordinatlarda çalışıyoruz (0-1 arası değerler)
        thumb_dist = np.linalg.norm(thumb_tip - wrist)    # Başparmak-bilek mesafesi
        index_dist = np.linalg.norm(index_tip - wrist)    # İşaret parmağı-bilek mesafesi  
        middle_dist = np.linalg.norm(middle_tip - wrist)  # Orta parmak-bilek mesafesi
        ring_dist = np.linalg.norm(ring_tip - wrist)      # Yüzük parmağı-bilek mesafesi
        pinky_dist = np.linalg.norm(pinky_tip - wrist)    # Serçe parmağı-bilek mesafesi
        
        # ============================================================================
        # 3. TEMEL ROCK KRİTERLERİ - İşaret ve serçe parmak açık olmalı
        # ============================================================================
        # Bu threshold değerleri deneme yanılma ile optimize edilmiştir
        # 0.12 = Normalize edilmiş koordinatlarda minimum açık parmak mesafesi (DÜŞÜRÜLDÜ)
        index_extended = index_dist > 0.12  # İşaret parmağı yeterince uzun/açık mı? (0.14 → 0.12)
        pinky_extended = pinky_dist > 0.12  # Serçe parmağı yeterince uzun/açık mı? (0.14 → 0.12)
        
        # ============================================================================
        # 4. ORTA PARMAKLAR KAPALI OLMALI - Rock'un en kritik özelliği
        # ============================================================================
        # Orta ve yüzük parmaklar, açık olan parmakların %85'i kadar kısa olmalı (ESNEK YAPILDI)
        # max(index_dist, pinky_dist) = En uzun açık parmağı bul
        # Bu parmağın %85'i kadar kısa ise -> kapalı kabul et (daha esnek)
        middle_shortened = middle_dist < max(index_dist, pinky_dist) * 0.85  # 0.80 → 0.85 (daha esnek)
        ring_shortened = ring_dist < max(index_dist, pinky_dist) * 0.85  # 0.80 → 0.85 (daha esnek)
        
        # ============================================================================
        # 5. Y KOORDİNAT POZİSYONLARI - Parmakların yukarı/aşağı konumu
        # ============================================================================
        # Y koordinatı: 0=üst, 1=alt (ekran koordinat sistemi)
        # Düşük Y değeri = yukarıda, yüksek Y değeri = aşağıda
        index_y = index_tip[1]    # İşaret parmağının Y konumu
        pinky_y = pinky_tip[1]    # Serçe parmağının Y konumu  
        middle_y = middle_tip[1]  # Orta parmağın Y konumu
        ring_y = ring_tip[1]      # Yüzük parmağının Y konumu
        thumb_y = thumb_tip[1]    # Başparmağın Y konumu
        
        # ============================================================================
        # 6. POZİSYON KONTROLÜ - Orta parmaklar aşağıda mı?
        # ============================================================================
        # min(index_y, pinky_y) = En yukarıdaki açık parmağın Y değeri
        # +0.03 = 3% tolerance (normalize koordinatlarda)
        # Orta parmaklar, açık parmakların 3% aşağısında olmalı
        middle_below = middle_y > min(index_y, pinky_y) + 0.03
        ring_below = ring_y > min(index_y, pinky_y) + 0.03
        
        # ============================================================================
        # 7. BAŞPARMAK DURUMU - Rock'ta genellikle kapalı veya nötr
        # ============================================================================
        # İki koşuldan biri yeterli:
        # 1. Başparmak, işaret parmağından kısa (mesafe olarak)
        # 2. Başparmak, işaret parmağından aşağıda (Y pozisyon olarak)
        thumb_status = thumb_dist < index_dist * 1.0 or thumb_y > index_y
        
        # ============================================================================
        # 8. PARMAKLAR ARASI MESAFE - İşaret ve serçe açılmış olmalı
        # ============================================================================
        # İki parmak ucu arasındaki direk mesafe (diagonal)
        index_pinky_distance = np.linalg.norm(index_tip - pinky_tip)
        # 0.15 = Minimum açılma mesafesi (normalize koordinatlarda) - DÜŞÜRÜLDÜ
        fingers_well_spread = index_pinky_distance > 0.15  # 0.18 → 0.15 (daha kolay)
        
        # ============================================================================
        # 9. BAŞPARMAK-SERÇE GENİŞLİK KONTROLÜ - Elin genel açılma durumu
        # ============================================================================
        # Başparmak ve serçe parmak arasındaki mesafe
        thumb_pinky_distance = np.linalg.norm(thumb_tip - pinky_tip)
        # Rock'ta bu mesafe çok düşük olabilir - DAHA DA DÜŞÜRÜLDÜ
        thumb_pinky_spread = thumb_pinky_distance > 0.05  # 0.08 → 0.05 (çok daha kolay)
        
        # ============================================================================
        # 10. YATAY AÇILMA KONTROLÜ - X ekseni boyunca açılma
        # ============================================================================
        # İşaret ve serçe parmağın X koordinat farkı
        index_pinky_x_spread = abs(index_tip[0] - pinky_tip[0])
        # 0.06 = Minimum yatay açılma (normalize koordinatlarda) - DÜŞÜRÜLDÜ
        good_horizontal_spread = index_pinky_x_spread > 0.06  # 0.08 → 0.06 (daha kolay)
        
        # ============================================================================
        # 11. UZUNLUK BENZERLİĞİ - İşaret ve serçe benzer uzunlukta olmalı
        # ============================================================================
        # İki parmağın bilekten mesafe farkı
        length_similar = abs(index_dist - pinky_dist) < 0.18
        
        # ============================================================================
        # 12. DİĞER GESTURE'LARDAN AYRIM - Karışmaması için
        # ============================================================================
        # "BİR" parmaktan ayırım: İşaret çok uzun, serçe çok kısa olmasın
        distinct_from_one = not (index_dist > pinky_dist * 1.6 and pinky_dist < 0.18)
        
        # "ÜÇ" parmaktan ayırım: Orta 3 parmak açık olmasın  
        distinct_from_three = not (index_dist > 0.22 and middle_dist > 0.22 and ring_dist > 0.22 and pinky_dist < 0.12)
        
        # ============================================================================
        # 13. ÜÇ KATMANLI DOĞRULAMA SİSTEMİ
        # ============================================================================
        
        # KATMAN 1: TEMEL ROCK ŞARTLARI
        # İşaret+serçe açık ve diğer gesture'lardan farklı
        basic_rock_shape = (
            index_extended and pinky_extended and 
            distinct_from_one and distinct_from_three
        )
        
        # KATMAN 2: ZORUNLU CORE VALİDASYON  
        # Orta parmaklar mutlaka kapalı olmalı (Rock'un en önemli özelliği)
        core_validation = (
            middle_shortened and ring_shortened
        )
        
        # KATMAN 3: EK VALİDASYON (En az 1 tanesi gerekli)
        # Bu kriterlerden en az biri sağlanmalı
        additional_validation = (
            fingers_well_spread or                                    # Parmaklar arası mesafe
            length_similar or                                         # Uzunluk benzerliği  
            (thumb_pinky_spread and good_horizontal_spread) or        # Başparmak-serçe mesafe + yatay açılma
            (thumb_status and (middle_below or ring_below))           # Başparmak durumu + orta parmaklar aşağıda
        )
        
        # ============================================================================
        # 14. FİNAL KARAR - 3 katmanın hepsi geçmeli
        # ============================================================================
        # Rock olarak kabul edilmesi için:
        # 1. Temel şartlar ✓
        # 2. Orta parmaklar kapalı ✓  
        # 3. En az 1 ek doğrulama ✓
        return basic_rock_shape and core_validation and additional_validation
    
    # Rock işareti kontrolü - daha yüksek önceliğe çıkarıldı, 1, 2, 3 parmak kontrollerinden sonra
    if is_rock_gesture(normalized_keypoints):
        return "rock"
    
    # ÖZEL TABANCA POZU TESPİTİ
    # Tabanca pozu: Başparmak, işaret parmağı ve orta parmak açık, diğerleri kapalı
    def is_gun_gesture(keypoints_norm):
        """Tabanca pozu tespit fonksiyonu - GELİŞTİRİLMİŞ VERSİYON"""
        # Parmak uçları
        thumb_tip = keypoints_norm[4]
        index_tip = keypoints_norm[8]
        middle_tip = keypoints_norm[12]
        ring_tip = keypoints_norm[16]
        pinky_tip = keypoints_norm[20]
        
        # Bilek
        wrist = keypoints_norm[0]
        
        # Mesafeler - daha hassas threshold'lar
        thumb_dist = np.linalg.norm(thumb_tip - wrist)
        index_dist = np.linalg.norm(index_tip - wrist)
        middle_dist = np.linalg.norm(middle_tip - wrist)
        ring_dist = np.linalg.norm(ring_tip - wrist)
        pinky_dist = np.linalg.norm(pinky_tip - wrist)
        
        # TEMEL PARMAK DURUMLARI - Daha hassas kontroller
        # İşaret parmağı kesinlikle açık olmalı
        index_definitely_extended = index_dist > 0.18
        
        # Orta parmak açık olmalı (daha esnek)
        middle_extended = middle_dist > 0.16
        
        # Yüzük ve serçe parmak kapalı olmalı (daha sıkı)
        ring_closed = ring_dist < 0.25
        pinky_closed = pinky_dist < 0.25
        
        # Başparmak kontrolü
        thumb_ok = check_thumb_position(thumb_tip, wrist, index_tip)
        
        # YATAY POZİSYON KONTROLÜ
        horizontal_ok = check_horizontal_position(index_tip, middle_tip, wrist)
        
        # L ŞEKLİ KONTROLÜ
        l_shape_ok = improved_l_shape_check(thumb_tip, index_tip, wrist)
        
        # ROTASYON KONTROLÜ
        rotation_ok = check_rotation_invariant(keypoints_norm)
        
        # Y POZİSYON KONTROLÜ - Daha hassas
        y_positions_ok = (
            abs(index_tip[1] - middle_tip[1]) < 0.1 and  # İşaret ve orta parmak benzer seviyede
            ring_tip[1] > index_tip[1] + 0.05 and        # Yüzük parmak daha aşağıda
            pinky_tip[1] > index_tip[1] + 0.05           # Serçe parmak daha aşağıda
        )
        
        # TEMEL KOŞULLAR
        basic_conditions = (
            index_definitely_extended and     # İşaret parmağı kesinlikle açık
            middle_extended and              # Orta parmak açık
            ring_closed and                  # Yüzük parmak kapalı
            pinky_closed                     # Serçe parmak kapalı
        )
        
        # GELİŞMİŞ KOŞULLAR - En az ikisinin sağlanması gerekiyor
        advanced_conditions = [
            horizontal_ok,    # Yatay pozisyon
            l_shape_ok,      # L şekli
            thumb_ok,        # Başparmak pozisyonu
            rotation_ok,     # Rotasyon invariant kontrol
            y_positions_ok   # Y pozisyonları uygun
        ]
        
        advanced_conditions_met = sum(advanced_conditions) >= 2
        
        # THUMBS UP'TAN AYRIM
        not_thumbs_up = not (
            thumb_dist > 0.25 and
            index_dist < 0.2 and
            abs(index_tip[0] - wrist[0]) < 0.08
        )
        
        # "BİR" PARMAKTAN AYRIM
        not_one_finger = not (
            index_dist > middle_dist * 1.5 and
            middle_dist < 0.2 and
            abs(index_tip[1] - middle_tip[1]) > 0.1
        )
        
        # FİNAL KARAR
        return (
            basic_conditions and          # Temel parmak durumları doğru
            advanced_conditions_met and   # Gelişmiş koşullardan en az ikisi sağlanıyor
            not_thumbs_up and            # Thumbs up değil
            not_one_finger               # "Bir" parmak değil
        )
    
    # Tabanca pozu kontrolü - rock kontrolünden sonra
    if is_gun_gesture(normalized_keypoints):
        return "hand_gun"
    
    # ÖNCELİK 1: YUMRUK (Fist) - EN ÖNCELİKLİ
    if max_distance < 0.35 and avg_distance < 0.25:
        return "fist"
    
    # ÖNCELİK 2: BAŞPARMAK HAREKETLERİ (Sadece diğer parmaklar kapalıysa)
    others_open_count = sum(1 for d in other_distances if d > 0.35)
    
    if others_open_count <= 1 and thumb_distance > 0.3:  # Diğer parmaklar kapalı, başparmak açık
        if thumb_y_diff < -0.03:  # Başparmak yukarıda (daha hassas)
            return "thumbs_up"
        elif thumb_y_diff > 0.03:  # Başparmak aşağıda (daha hassas)
            return "thumbs_down"
    
    # ÖNCELİK 3: 2 PARMAK İŞARETİ (İşaret ve orta parmak açık, diğerleri kapalı)
    # 2 parmak için daha net ayırt edilebilir threshold değerleri
    if (index_distance > 0.28 and middle_distance > 0.28 and  # İşaret ve orta parmak açık (threshold daha da düşürüldü)
        ring_distance < 0.30 and  # YÜZÜK PARMAK KAPALI - 3 parmaktan ayrım için kritik
        thumb_distance < 0.7 and pinky_distance < 0.28):  # Pinky threshold biraz artırıldı
        return "2"
    
    # ÖNCELİK 4: MÜKEMMEL PARMAK SAYMA SİSTEMİ (PINKY ANAHTARI + FALLBACK)
    
    # Temel threshold'lar
    thumb_others_ratio = thumb_distance / others_avg if others_avg > 0 else 0
    
    # STEP 1: Pinky ile 3 vs 4/5 ayırımı - KONSERVATİF AYAR
    if pinky_distance < 0.40:  # Serçe parmak kapalı
        # PINKY KAPALI → 3 PARMAK (Index+Middle+Ring açık)
        if (index_distance > 0.28 and middle_distance > 0.28 and 
            ring_distance > 0.28 and  # YÜZÜK PARMAK AÇIK - 3 parmak için önemli özellik
            thumb_distance < 0.32):  # Başparmak kapalı
            return "3"
    
    elif pinky_distance > 0.35:  # Serçe parmak açık
        # PINKY AÇIK → 4 veya 5 parmak
        
        # STEP 2: Thumb ile 4 vs 5 ayırımı
        if thumb_distance < 0.28:  # Başparmak kapalı
            # THUMB KAPALI → 4 PARMAK (Index+Middle+Ring+Pinky açık)
            if (index_distance > 0.28 and middle_distance > 0.28 and
                ring_distance > 0.28):  # Ana parmaklar açık
                return "4"
        
        elif thumb_distance > 0.28:  # Başparmak açık
            # THUMB AÇIK → 5 PARMAK (Tümü açık)
            if (index_distance > 0.28 and middle_distance > 0.28 and
                ring_distance > 0.28):  # Ana parmaklar açık
                return "5"
    
    # ÖNCELİK 4.5: FALLBACK BASİT SİSTEM (Eğer PINKY sistemi çalışmazsa)
    
    # Temel açık/kapalı tanımları - KONSERVATİF THRESHOLD'LAR
    thumb_open = thumb_distance > 0.35
    index_open = index_distance > 0.32  # 0.29 → 0.32 (daha konservatif)
    middle_open = middle_distance > 0.35
    ring_open = ring_distance > 0.35
    pinky_open = pinky_distance > 0.45  # 0.4 → 0.45 (çok az daha kolay)
    
    # Index, Middle, Ring (ana 3 parmak) durumu
    main_fingers_open = index_open and middle_open and ring_open
    
    if main_fingers_open:
        # Ana 3 parmak açık - şimdi thumb ve pinky'ye bakıyoruz
        
        if thumb_open and pinky_open:
            # 5 PARMAK: Tümü açık
            return "5"
        elif thumb_open and not pinky_open:
            # 4 PARMAK: Baş parmak açık, serçe kapalı (ama ana 3'ü açık)
            return "4"
        elif not thumb_open and pinky_open:
            # 4 PARMAK: Serçe açık, baş parmak kapalı (ama ana 3'ü açık)  
            return "4"
        elif not thumb_open and not pinky_open:
            # 3 PARMAK: Sadece ana 3 parmak açık
            return "3"
    
    # ÖNCELİK 5: DİĞER PARMAK KOMBİNASYONLARI
    open_fingers = []
    threshold = 0.35
    
    tips = [thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip]
    for i, tip in enumerate(tips):
        distance = np.linalg.norm(tip - wrist)
        if distance > threshold:
            open_fingers.append(i)
    
    total_open = len(open_fingers)
    
    # 2 parmak için fallback (özel durum kontrolü)
    if total_open == 2:
        # İşaret ve orta parmak mı açık?
        if 1 in open_fingers and 2 in open_fingers:
            return "2"
        # İşaret ve serçe parmak açık mı? (Rock işareti)
        elif 1 in open_fingers and 4 in open_fingers:
            # Ek doğrulama kontrolü - orta ve yüzük parmaklar kapalı olmalı, daha yüksek threshold
            middle_closed = np.linalg.norm(middle_tip - wrist) < 0.32
            ring_closed = np.linalg.norm(ring_tip - wrist) < 0.32
            
            # İşaret ve serçe parmaklar arasındaki mesafe (açılma) - daha düşük threshold
            index_pinky_distance = np.linalg.norm(index_tip - pinky_tip)
            fingers_spread = index_pinky_distance > 0.15
            
            # İşaret ve serçe parmaklar açık, orta ve yüzük kapalı ve arada mesafe var
            if (middle_closed and ring_closed and fingers_spread) or (1 in open_fingers and 4 in open_fingers and not 0 in open_fingers and not 2 in open_fingers and not 3 in open_fingers):
                return "rock"
            
        # Diğer 2 parmak kombinasyonları
        return "2"
    elif total_open == 1:
        return "1"
    
    # ÖNCELİK 6: ÖZEL HAREKETLER
    
    # Leziz/OK: Thumb-Index yakın, diğerleri açık
    """
    thumb_index_distance = np.linalg.norm(thumb_tip - index_tip)
    if thumb_index_distance < 0.08 and others_open_count >= 2:
        return "leziz"
    """
    
    # Shaka: Thumb ve Pinky açık, ortadakiler kapalı
    thumb_open_shaka = thumb_distance > 0.4
    pinky_open_shaka = pinky_distance > 0.4
    middle_closed = middle_distance < 0.3 and ring_distance < 0.3 and index_distance < 0.3
    if thumb_open_shaka and pinky_open_shaka and middle_closed:
        return "shaka_call_me"
    
    # Bozkurt: Index ve Pinky açık, thumb açık, ortadakiler kapalı
    index_open_boz = index_distance > 0.4
    pinky_open_boz = pinky_distance > 0.4
    thumb_open_boz = thumb_distance > 0.3
    middle_ring_closed = middle_distance < 0.3 and ring_distance < 0.3
    if index_open_boz and pinky_open_boz and thumb_open_boz and middle_ring_closed:
        return "bozkurt"
    
    # Rock: Index ve Pinky açık, thumb kapalı, ortadakiler kapalı  
    thumb_closed_rock = thumb_distance < 0.40
    index_open_rock = index_distance > 0.25
    pinky_open_rock = pinky_distance > 0.25
    middle_ring_closed_rock = middle_distance < 0.35 and ring_distance < 0.35
    
    # Rock ve 4 parmak ayrımı için özel kontrol
    # Rock işaretinde işaret ve serçe parmaklar arasında diğer parmaklar kapalıdır
    rock_vs_four = False
    if index_open_rock and pinky_open_rock:
        # İşaret ve serçe parmak açık
        if middle_ring_closed_rock:
            # Orta parmaklar kapalı, rock olabilir
            rock_vs_four = True
        # İşaret ve serçe parmakların konumlarına bak
        index_y = index_tip[1]
        pinky_y = pinky_tip[1]
        middle_y = middle_tip[1]
        ring_y = ring_tip[1]
        
        # İşaret ve serçe parmak arasındaki mesafe kontrolü
        index_pinky_distance = np.linalg.norm(index_tip - pinky_tip)
        distinct_spread = index_pinky_distance > 0.15
        
        # Orta parmaklar aşağıda mı? - daha belirgin bir aşağıda olma durumu
        if middle_y > min(index_y, pinky_y) + 0.05 and ring_y > min(index_y, pinky_y) + 0.05:
            rock_vs_four = True
            
        # İşaret ve serçe parmak benzer uzunlukta mı?
        similar_length = abs(index_distance - pinky_distance) < 0.12
        if similar_length and distinct_spread:
            rock_vs_four = True
    
    # Rock işareti tespit koşulu - özellikle 1 ve 3 parmak işaretinden ayırt etmeye çalışıyoruz
    if (index_open_rock and pinky_open_rock and 
        (thumb_closed_rock or thumb_distance < pinky_distance * 0.8) and 
        (middle_ring_closed_rock or rock_vs_four)):
        # Bir parmak ve üç parmak işaretlerinden ayırıcı ek kontroller
        not_one_finger = not (index_distance > pinky_distance * 1.5 and middle_distance < 0.25 and ring_distance < 0.25)
        not_three_finger = not (middle_distance > 0.3 and ring_distance > 0.3)
        
        if not_one_finger and not_three_finger:
            return "rock"
    
    # Gun: Thumb ve Index açık, diğerleri kapalı, L şekli
    thumb_open_gun = thumb_distance > 0.4
    index_open_gun = index_distance > 0.4
    others_closed = middle_distance < 0.3 and ring_distance < 0.3 and pinky_distance < 0.3
    if thumb_open_gun and index_open_gun and others_closed:
        # L şekli kontrolü (açı hesabı)
        v1 = index_tip - wrist
        v2 = thumb_tip - wrist
        cosine_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        angle = np.arccos(np.clip(cosine_angle, -1, 1)) * 180 / np.pi
        if 45 < angle < 120:
            return "hand_gun"
    
    return "none"

def draw_gesture_text(frame, gesture, position):
    """Hareket adını ekranda gösterir"""
    gesture_names = {
        "thumbs_up": " Thumbs Up",
        "thumbs_down": " Thumbs Down", 
        "fist": " Yumruk",
        "bozkurt": " Bozkurt",
        "rock": " Rockbozkurt",
        "leziz": " Leziz",
        "shaka_call_me": " Shaka",
        "hand_gun": " Hand Gun",
        "1": " Bir",
        "2": " iki", 
        "3": " uc",
        "4": " dort",
        "5": " bes",
        "none": "❓ Bilinmeyen"
    }
    
    text = gesture_names.get(gesture, gesture)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    color = (0, 255, 0)  # Yeşil
    thickness = 2
    
    # Arka plan kutusu
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    cv2.rectangle(frame, (position[0]-5, position[1]-text_size[1]-10), 
                  (position[0]+text_size[0]+5, position[1]+5), (0, 0, 0), -1)
    
    cv2.putText(frame, text, position, font, font_scale, color, thickness)

def check_horizontal_position(index_tip, middle_tip, wrist):
    """Yatay pozisyon kontrolü için geliştirilmiş fonksiyon"""
    # İşaret ve orta parmağın yatay pozisyonu
    index_horizontal = abs(index_tip[0] - wrist[0]) > 0.05
    middle_horizontal = abs(middle_tip[0] - wrist[0]) > 0.05
    
    # İki parmağın da aynı yönde olması
    same_direction = (
        (index_tip[0] > wrist[0] and middle_tip[0] > wrist[0]) or  # Sağa doğru
        (index_tip[0] < wrist[0] and middle_tip[0] < wrist[0])     # Sola doğru
    )
    
    # Y pozisyonlarının benzerliği
    y_aligned = abs(index_tip[1] - middle_tip[1]) < 0.08
    
    return index_horizontal and middle_horizontal and same_direction and y_aligned

def improved_l_shape_check(thumb_tip, index_tip, wrist):
    """L şekli kontrolü için geliştirilmiş fonksiyon"""
    # Vektörler
    thumb_vector = thumb_tip - wrist
    index_vector = index_tip - wrist
    
    # Normalize edilmiş vektörler
    thumb_norm = thumb_vector / np.linalg.norm(thumb_vector)
    index_norm = index_vector / np.linalg.norm(index_vector)
    
    # Açı hesaplama
    dot_product = np.dot(thumb_norm, index_norm)
    angle = np.arccos(np.clip(dot_product, -1.0, 1.0)) * 180 / np.pi
    
    # Daha geniş açı aralığı ve minimum uzunluk kontrolü
    min_length = 0.15  # Minimum uzunluk threshold'u
    return (55 <= angle <= 135 and 
            np.linalg.norm(thumb_vector) > min_length and 
            np.linalg.norm(index_vector) > min_length)

def check_thumb_position(thumb_tip, wrist, index_tip):
    """Başparmak pozisyonu kontrolü için geliştirilmiş fonksiyon"""
    # Başparmak yukarıda olmalı
    thumb_above = thumb_tip[1] < wrist[1]
    
    # Başparmak işaret parmağından çok uzak olmamalı
    thumb_index_dist = np.linalg.norm(thumb_tip - index_tip)
    reasonable_distance = thumb_index_dist < 0.3
    
    # Başparmak yeterince açık olmalı
    thumb_extension = np.linalg.norm(thumb_tip - wrist) > 0.15
    
    return thumb_above and reasonable_distance and thumb_extension

def check_rotation_invariant(keypoints_norm):
    """Farklı açılardan gelen hand gun işaretlerini tespit etmek için rotasyon kontrolü"""
    # Parmak uçları
    thumb_tip = keypoints_norm[4]
    index_tip = keypoints_norm[8]
    middle_tip = keypoints_norm[12]
    wrist = keypoints_norm[0]
    
    # Ana vektörler
    thumb_vec = thumb_tip - wrist
    index_vec = index_tip - wrist
    middle_vec = middle_tip - wrist
    
    # Vektör uzunlukları
    thumb_len = np.linalg.norm(thumb_vec)
    index_len = np.linalg.norm(index_vec)
    middle_len = np.linalg.norm(middle_vec)
    
    # Uzunluk oranları (rotasyondan bağımsız)
    length_ratio_ok = (
        0.7 < thumb_len / index_len < 1.3 and
        0.7 < middle_len / index_len < 1.3
    )
    
    # Açılar (rotasyondan bağımsız)
    dot_thumb_index = np.dot(thumb_vec, index_vec) / (thumb_len * index_len)
    angle_thumb_index = np.arccos(np.clip(dot_thumb_index, -1.0, 1.0)) * 180 / np.pi
    
    angle_ok = 45 < angle_thumb_index < 135
    
    return length_ratio_ok and angle_ok

def check_finger_height_difference(finger_tip, other_tips, wrist, min_height_diff=0.02):
    """Bir parmağın diğer parmaklardan ne kadar yukarıda olduğunu kontrol eder"""
    finger_y = finger_tip[1]
    other_y_positions = [tip[1] for tip in other_tips]
    
    # En az yarısından yukarıda olmalı (daha esnek kontrol)
    above_count = sum(1 for other_y in other_y_positions if finger_y < other_y + min_height_diff)
    mostly_above = above_count >= len(other_y_positions) // 2
    
    # Parmak bilekten yukarıda mı? (daha esnek)
    is_above_wrist = finger_y < wrist[1] + 0.05  # Bilek toleransı eklendi
    
    return mostly_above and is_above_wrist

def check_finger_straightness(tip, pip, wrist, min_angle=160):
    """Parmağın ne kadar düz olduğunu kontrol eder"""
    # Vektörler
    vec1 = pip - wrist
    vec2 = tip - pip
    
    # Vektörlerin normalizasyonu
    vec1_norm = vec1 / np.linalg.norm(vec1)
    vec2_norm = vec2 / np.linalg.norm(vec2)
    
    # Açı hesaplama
    dot_product = np.dot(vec1_norm, vec2_norm)
    angle = np.arccos(np.clip(dot_product, -1.0, 1.0)) * 180 / np.pi
    
    return angle > min_angle

def check_other_fingers_closed(keypoints_norm, max_dist=0.30, min_height_diff=0.02):
    """Diğer parmakların kapalı olduğunu kontrol eder - daha esnek versiyon"""
    # Parmak uçları ve eklemler
    middle_tip = keypoints_norm[12]
    ring_tip = keypoints_norm[16]
    pinky_tip = keypoints_norm[20]
    thumb_tip = keypoints_norm[4]
    wrist = keypoints_norm[0]
    index_tip = keypoints_norm[8]
    
    # Mesafeler - daha esnek kontrol
    middle_dist = np.linalg.norm(middle_tip - wrist)
    ring_dist = np.linalg.norm(ring_tip - wrist)
    pinky_dist = np.linalg.norm(pinky_tip - wrist)
    thumb_dist = np.linalg.norm(thumb_tip - wrist)
    
    # En az 3 parmak kapalı olmalı
    closed_count = sum([
        middle_dist < max_dist,
        ring_dist < max_dist,
        pinky_dist < max_dist,
        thumb_dist < max_dist
    ])
    distances_ok = closed_count >= 3
    
    # Y pozisyon kontrolü - daha esnek
    y_positions_ok = sum([
        middle_tip[1] > index_tip[1],  # Sadece aşağıda olması yeterli
        ring_tip[1] > index_tip[1],
        pinky_tip[1] > index_tip[1]
    ]) >= 2  # En az 2 parmak aşağıda olmalı
    
    return distances_ok and y_positions_ok

def main():
    """Ana webcam uygulaması"""
    # Model yükle
    model = YOLO('../models/best.pt')
    
    # Webcam başlat
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("🎯 Hareket Tanıma Sistemi Başlatıldı!")
    print("📋 Tanınan Hareketler:")
    print("   👍 Thumbs Up, 👎 Thumbs Down, ✊ Yumruk")
    print("   🐺 Bozkurt, 🤘 Rock, 👌 Leziz, 🤙 Shaka")
    print("   🔫 Hand Gun, ☝️1-🖐️5 Parmak Sayma")
    print("   'q' tuşu ile çıkış")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Görüntü kalitesini artır
        frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=30)
        
        # YOLO ile keypoint tespiti
        results = model(frame, conf=0.5, imgsz=640, verbose=False)
        
        # Her tespit edilen el için
        for result in results:
            if result.keypoints is not None:
                for keypoint in result.keypoints.data:
                    # Keypoint'leri normalize et (0-1 arası)
                    kpts = keypoint.cpu().numpy()
                    
                    if len(kpts) >= 21:  # 21 keypoint kontrolü
                        # Sadece x,y koordinatlarını al
                        keypoints_2d = kpts[:21, :2]
                        
                        # Hareket sınıflandırması
                        gesture = gesture_classifier(keypoints_2d)
                        
                        # Sonucu ekranda göster
                        if gesture != "none":
                            # El merkezini bul
                            center_x = int(np.mean(keypoints_2d[:, 0]))
                            center_y = int(np.mean(keypoints_2d[:, 1]))
                            
                            # Hareket adını göster
                            draw_gesture_text(frame, gesture, (center_x, center_y - 50))
        
        # Keypoint'leri çiz
        annotated_frame = results[0].plot() if results else frame
        
        # Görüntüyü göster
        cv2.imshow('🎯 Hareket Tanıma Sistemi', annotated_frame)
        
        # 'q' tuşu ile çıkış
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("👋 Sistem kapatıldı!")

if __name__ == "__main__":
    main() 