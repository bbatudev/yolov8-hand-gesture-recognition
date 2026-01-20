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
        
        # SADECE İŞARET PARMAĞI KALKIK - Çok sıkı kriterler
        
        # İşaret parmağı açık - daha düşük threshold
        index_open = index_wrist_dist > 0.18 and index_y < wrist_y  # 0.15 → 0.18 (biraz daha sıkı)
        
        # DİĞER TÜM PARMAKLAR KESINLIKLE KAPALI - çok sıkı kriterler
        middle_closed = middle_wrist_dist < 0.25 or middle_y > index_y + 0.08  # Daha sıkı
        ring_closed = ring_wrist_dist < 0.25 or ring_y > index_y + 0.08  # Daha sıkı
        pinky_closed = pinky_wrist_dist < 0.35 or pinky_y > index_y + 0.08  # Daha sıkı
        thumb_closed = thumb_wrist_dist < 0.35 or thumb_y > index_y + 0.05  # Daha sıkı
        
        # İşaret parmağı diğerlerinden belirgin şekilde daha uzun/yukarıda - sıkı kriterler
        index_prominent = (
            index_wrist_dist > max(middle_wrist_dist, ring_wrist_dist, pinky_wrist_dist) * 1.2 and  # 1.1 → 1.2 (daha sıkı)
            index_y < min(middle_y, ring_y, pinky_y) - 0.05  # Daha belirgin yukarıda
        )
        
        # İşaret parmağı en yüksek konumda (Y koordinatı en düşük) - sıkı kontrol
        index_highest = (
            index_y < middle_y - 0.08 and  # 0.05 → 0.08 (daha sıkı)
            index_y < ring_y - 0.08 and   # 0.05 → 0.08 (daha sıkı)
            index_y < pinky_y - 0.08      # 0.05 → 0.08 (daha sıkı)
        )
        
        # Diğer parmaklar birbirine yakın ve aşağıda (kapalı pozisyon)
        other_fingers_down = (
            abs(middle_y - ring_y) < 0.08 and
            abs(ring_y - pinky_y) < 0.08 and
            abs(middle_x - ring_x) < 0.08 and
            abs(ring_x - pinky_x) < 0.08 and
            # Hepsi işaret parmağından aşağıda
            middle_y > index_y + 0.05 and
            ring_y > index_y + 0.05 and
            pinky_y > index_y + 0.05
        )
        
        # YALNIZCA İŞARET PARMAĞI KALKIK - Çok sıkı doğrulama
        return (
            index_open and 
            middle_closed and ring_closed and pinky_closed and thumb_closed and
            (index_prominent or index_highest) and
            other_fingers_down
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
        
        # Parmak mesafeleri
        thumb_dist = np.linalg.norm(thumb_tip - wrist)
        index_dist = np.linalg.norm(index_tip - wrist)
        middle_dist = np.linalg.norm(middle_tip - wrist)
        ring_dist = np.linalg.norm(ring_tip - wrist)
        pinky_dist = np.linalg.norm(pinky_tip - wrist)
        
        # DENGELI SINIRLAR - Thumbs up'tan ayrım sağlayacak kadar sıkı ama çalışacak kadar esnek
        # İşaret parmağı mutlaka açık olmalı (thumbs up'tan ayrım için kritik)
        index_definitely_extended = index_dist > 0.20  # 0.28 → 0.20 (daha esnek)
        
        # Başparmak ve orta parmak açık
        thumb_extended = thumb_dist > 0.18  # 0.22 → 0.18 (eski haline döndü)
        middle_extended = middle_dist > 0.18  # 0.22 → 0.18 (eski haline döndü)
        
        # "BİR" PARMAKTAN AYIRT İÇİN ÖNEMLİ: Orta parmak da mutlaka açık olmalı
        # "Bir" parmakta sadece işaret parmağı açık, orta parmak kapalı olur
        middle_definitely_extended = middle_dist > 0.20  # Orta parmak kesinlikle açık olmalı
        
        # Yüzük ve serçe parmak kapalı olmalı - makul sınır
        ring_closed = ring_dist < 0.28  # 0.25 → 0.28 (biraz daha esnek)
        pinky_closed = pinky_dist < 0.28  # 0.25 → 0.28 (biraz daha esnek)
        
        # Parmakların X ve Y pozisyonları
        thumb_x = thumb_tip[0]
        thumb_y = thumb_tip[1]
        index_x = index_tip[0]
        index_y = index_tip[1]
        middle_x = middle_tip[0]
        middle_y = middle_tip[1]
        wrist_x = wrist[0]
        wrist_y = wrist[1]
        
        # "BİR" PARMAKTAN AYIRT KONTROLLERI
        # "Bir" parmakta işaret parmağı tek başına yukarıda, orta parmak aşağıda olur
        not_one_finger_pattern = not (
            # İşaret parmağı açık ama orta parmak kapalı pattern'i
            index_dist > 0.25 and middle_dist < 0.15 and
            # İşaret parmağı diğer parmakların çok üstünde
            index_y < middle_y - 0.08 and index_y < ring_y - 0.08 and index_y < pinky_y - 0.08
        )
        
        # İşaret ve orta parmakların ikisi de açık ve benzer seviyede olmalı
        both_fingers_extended = (
            index_definitely_extended and middle_definitely_extended and
            # İkisi de benzer Y seviyesinde (yatay)
            abs(index_y - middle_y) < 0.15
        )
        
        # YATAY KONTROL - Makul hassaslık
        # İşaret parmağı yatay konumda olmalı (thumbs up'ta dikey)
        index_horizontal = abs(index_x - wrist_x) > 0.06  # 0.12 → 0.06 (daha esnek ama hala etkili)
        
        # SOL YATIK POZİSYON İÇİN MAKUL KONTROLLER
        left_leaning_gun = False
        right_leaning_gun = False
        
        # SOL YATIK: İşaret ve orta parmak SOL tarafa bakıyor
        if index_x < wrist_x and middle_x < wrist_x:
            # Her iki parmak da bilekten SOLDA olmalı
            index_left_distance = wrist_x - index_x  # Ne kadar solda
            middle_left_distance = wrist_x - middle_x
            
            # SOL YATIK için makul kriterler
            left_criteria = [
                # 1. Her iki parmak da solda olmalı
                index_left_distance > 0.05 and middle_left_distance > 0.05,  # 0.08 → 0.05 (esnek)
                
                # 2. Y değerleri benzer olmalı (yatay hizalı)
                abs(index_y - middle_y) < 0.12,  # 0.08 → 0.12 (daha esnek)
                
                # 3. İşaret ve orta parmak birbirine yakın olmalı
                abs(index_x - middle_x) < 0.15,  # 0.12 → 0.15 (daha esnek)
                
                # 4. Başparmak yukarıda olmalı (L şekli)
                thumb_y < wrist_y  # 0.08 → 0 (çok daha esnek)
            ]
            
            left_leaning_gun = all(left_criteria)
        
        # SAĞA YATIK: İşaret ve orta parmak SAĞ tarafa bakıyor
        elif index_x > wrist_x and middle_x > wrist_x:
            # Her iki parmak da bilekten SAĞDA olmalı
            index_right_distance = index_x - wrist_x  # Ne kadar sağda
            middle_right_distance = middle_x - wrist_x
            
            # SAĞA YATIK için makul kriterler
            right_criteria = [
                # 1. Her iki parmak da sağda olmalı
                index_right_distance > 0.05 and middle_right_distance > 0.05,  # 0.08 → 0.05 (esnek)
                
                # 2. Y değerleri benzer olmalı (yatay hizalı)
                abs(index_y - middle_y) < 0.12,  # 0.08 → 0.12 (daha esnek)
                
                # 3. İşaret ve orta parmak birbirine yakın olmalı
                abs(index_x - middle_x) < 0.15,  # 0.12 → 0.15 (daha esnek)
                
                # 4. Başparmak yukarıda olmalı (L şekli)
                thumb_y < wrist_y  # 0.08 → 0 (çok daha esnek)
            ]
            
            right_leaning_gun = all(right_criteria)
        
        # Genel yatay orientasyon
        horizontal_orientation = left_leaning_gun or right_leaning_gun
        
        # L ŞEKLİ AÇISI KONTROLÜ - Daha esnek
        thumb_vector = np.array([thumb_x - wrist_x, thumb_y - wrist_y])
        index_vector = np.array([index_x - wrist_x, index_y - wrist_y])
        
        l_shape_angle = False
        if np.linalg.norm(thumb_vector) > 0.03 and np.linalg.norm(index_vector) > 0.03:  # 0.05 → 0.03 (esnek)
            dot_product = np.dot(thumb_vector, index_vector)
            magnitude_thumb = np.linalg.norm(thumb_vector)
            magnitude_index = np.linalg.norm(index_vector)
            
            cosine_angle = dot_product / (magnitude_thumb * magnitude_index)
            cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
            angle_degrees = np.arccos(cosine_angle) * 180 / np.pi
            
            # L şekli için daha geniş açı aralığı
            l_shape_angle = 60 <= angle_degrees <= 130  # 70-120 → 60-130 (eski haline döndü)
        
        # BAŞPARMAK POZİSYON KONTROLÜ
        thumb_up_normal = thumb_y < wrist_y + 0.02  # Çok daha esnek
        
        # İşaret ve orta parmakların uzunluk benzerliği - esnek
        index_middle_similar_length = abs(index_dist - middle_dist) < 0.12  # 0.08 → 0.12 (daha esnek)
        
        # THUMBS UP'TAN AYRIM - Makul hassaslık
        not_thumbs_up_position = not (
            index_y < wrist_y - 0.05 and  # 0.08 → 0.05 (daha esnek)
            abs(index_x - wrist_x) < 0.06  # 0.04 → 0.06 (daha esnek)
        )
        
        # 2 PARMAK İŞARETİNDEN AYRIM - Ring parmak kapalı olmalı
        not_two_finger = ring_closed and pinky_closed
        
        # TEMEL GEOMETRİK DOĞRULAMA - "BİR" PARMAKTAN AYRIM EKLENDİ
        basic_gun_shape = (
            # Ana parmaklar açık - ÖNEMLİ: hem işaret hem orta parmak açık
            thumb_extended and both_fingers_extended and
            # Diğer parmaklar kapalı
            not_two_finger and
            # Thumbs up değil
            not_thumbs_up_position and
            # "Bir" parmak pattern'i değil
            not_one_finger_pattern and
            # İşaret parmağı yatay (en önemli kriter)
            index_horizontal
        )
        
        # HAND GUN TESPİTİ - "BİR" PARMAKTAN NET AYRIM
        return (
            # Temel şekil doğru
            basic_gun_shape and
            # Ya yatay pozisyon ya da L şekli açısı (en az biri)
            (horizontal_orientation or l_shape_angle or thumb_up_normal)
        )
    
    # Tabanca pozu kontrolü - rock kontrolünden sonra
    if is_gun_gesture(normalized_keypoints):
        return "hand_gun"
    
    # ÖNCELİK 1: YUMRUK (Fist) - EN ÖNCELİKLİ
    if max_distance < 0.35 and avg_distance < 0.25:
        return "fist"
    
    # ÖNCELİK 2: BAŞPARMAK HAREKETLERİ (Sadece diğer parmaklar kapalıysa)
    others_open_count = sum(1 for d in other_distances if d > 0.35)
    
    if others_open_count <= 1:  # Diğer parmaklar kapalı
        # Başparmak açık kontrolü - ultra hassas
        thumb_is_open = thumb_distance > 0.22  # 0.25 -> 0.22 (daha da hassas)
        
        # X ekseni hareketleri - YENİ: Dışarı taşındı
        thumb_x_diff = abs(thumb_tip[0] - wrist[0])
        pinky_x_diff = abs(pinky_tip[0] - wrist[0])
        
        # Serçe parmak pozisyon kontrolü - Shaka vs Thumbs up ayrımı için kritik
        pinky_forward_extended = (
            pinky_distance > 0.10 and  # 0.12 -> 0.10 (daha da hassas)
            pinky_x_diff > 0.06  # 0.08 -> 0.06 (daha da hassas)
        )
        
        # Y pozisyon kontrolü - daha hassas
        thumb_y_diff = thumb_tip[1] - wrist[1]
        
        # Serçe parmak Y pozisyon kontrolü
        pinky_y_diff = pinky_tip[1] - wrist[1]
        
        if thumb_is_open:
            # SHAKA vs THUMBS UP AYIRIMI - Çok daha detaylı
            if pinky_forward_extended:
                # Serçe parmak başparmaktan daha yana açık olmalı
                if pinky_x_diff > thumb_x_diff:
                    return "shaka_call_me"
            
            # THUMBS UP/DOWN KONTROLÜ - Daha hassas
            elif abs(thumb_x_diff) < 0.08:  # Başparmak çok yana açık değilse
                if thumb_y_diff < -0.02:  # Başparmak yukarıda
                    return "thumbs_up"
                elif thumb_y_diff > 0.02:  # Başparmak aşağıda
                    return "thumbs_down"

    # Shaka: Thumb ve Pinky açık, ortadakiler kapalı
    def is_shaka_gesture(keypoints_norm):
        """
        Shaka (🤙) işareti tespit fonksiyonu - Ultra hassas versiyon 2.0
        
        Shaka işaretinin özellikleri:
        1. Başparmak hafif açık
        2. Serçe parmak belirgin şekilde yana açık
        3. Orta parmaklar gevşek kapalı
        4. Serçe parmak başparmaktan daha yana açık
        """
        
        # ============================================================================
        # 1. PARMAK NOKTALARI
        # ============================================================================
        thumb_tip = keypoints_norm[4]
        index_tip = keypoints_norm[8]
        middle_tip = keypoints_norm[12]
        ring_tip = keypoints_norm[16]
        pinky_tip = keypoints_norm[20]
        wrist = keypoints_norm[0]
        
        # ============================================================================
        # 2. MESAFE VE POZİSYON HESAPLAMALARI
        # ============================================================================
        # Mesafeler
        thumb_dist = np.linalg.norm(thumb_tip - wrist)
        index_dist = np.linalg.norm(index_tip - wrist)
        middle_dist = np.linalg.norm(middle_tip - wrist)
        ring_dist = np.linalg.norm(ring_tip - wrist)
        pinky_dist = np.linalg.norm(pinky_tip - wrist)
        
        # X ekseni hareketleri
        thumb_x_diff = abs(thumb_tip[0] - wrist[0])
        pinky_x_diff = abs(pinky_tip[0] - wrist[0])
        
        # Y ekseni hareketleri
        thumb_y_diff = thumb_tip[1] - wrist[1]
        pinky_y_diff = pinky_tip[1] - wrist[1]
        
        # Parmaklar arası mesafeler
        thumb_pinky_dist = np.linalg.norm(thumb_tip - pinky_tip)
        
        # ============================================================================
        # 3. TEMEL KRİTERLER - ULTRA HASSAS
        # ============================================================================
        # Başparmak açık olmalı - minimal threshold
        thumb_extended = thumb_dist > 0.08  # 0.10 -> 0.08
        
        # Serçe parmak açık ve YANDA olmalı - ultra hassas
        pinky_side_extended = (
            pinky_dist > 0.08 and  # 0.10 -> 0.08
            pinky_x_diff > 0.06    # 0.08 -> 0.06
        )
        
        # Orta parmaklar kapalı - çok daha esnek
        middle_fingers_closed = (
            index_dist < 0.22 and    # 0.20 -> 0.22
            middle_dist < 0.22 and   # 0.20 -> 0.22
            ring_dist < 0.22         # 0.20 -> 0.22
        )
        
        # ============================================================================
        # 4. THUMBS UP'TAN AYIRT ETME - DAHA DETAYLI
        # ============================================================================
        # Serçe parmak başparmaktan daha yana açık olmalı
        pinky_more_sideways = pinky_x_diff > thumb_x_diff
        
        # Başparmak-serçe mesafesi kontrolü - daha hassas
        good_thumb_pinky_spread = thumb_pinky_dist > 0.12  # 0.15 -> 0.12
        
        # Serçe parmak diğerlerinden daha açık olmalı
        pinky_most_extended = pinky_dist > max(index_dist, middle_dist, ring_dist)
        
        # Serçe parmak Y pozisyonu kontrolü
        pinky_not_too_high = pinky_y_diff > -0.15  # Çok yukarıda olmamalı
        
        # ============================================================================
        # 5. SHAKA TESPİTİ - DAHA ESNEK VE HASSAS
        # ============================================================================
        return (
            # Ana kriterler
            thumb_extended and
            pinky_side_extended and
            middle_fingers_closed and
            # Ek kriterlerden EN AZ İKİSİ sağlanmalı
            sum([
                pinky_more_sideways,
                good_thumb_pinky_spread,
                pinky_most_extended,
                pinky_not_too_high
            ]) >= 2
        )
    
    # Shaka kontrolü
    if is_shaka_gesture(normalized_keypoints):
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
        middle_y = middle_tip[1]
        ring_y = ring_tip[1]
        pinky_y = pinky_tip[1]
        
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
        "rock": " Rock",
        "leziz": " Leziz",
        "shaka_call_me": " Shaka",
        "hand_gun": " Hand Gun",
        "1": " Bir",
        "2": " İki", 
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

def main():
    """Ana webcam uygulaması"""
    # Model yükle
    model = YOLO('runs/pose/train/weights/best.pt')
    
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