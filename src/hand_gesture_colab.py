# Gerekli kütüphanelerin kurulumu
# !pip install ultralytics opencv-python numpy pillow
# !pip install ipython

"""
===============================================================================
                    HAND GESTURE RECOGNITION ALGORITHM - SUMMARY
===============================================================================

This code detects hand gestures using MediaPipe 21 keypoint system.
Coordinates are normalized: X(0-1 left-right), Y(0-1 top-bottom)

BASIC ALGORITHM LOGIC:
- Distance from each fingertip to wrist is calculated (Euclidean distance)
- Open/closed finger detection using threshold values
- Multiple validation layers prevent false positives

MAIN GESTURE ALGORITHMS:
1. ONE FINGER (1): Index open, others closed + height control
2. TWO FINGERS (2): Index+middle open, ring MUST be closed, similar position
3. THREE FINGERS (3): Index+middle+ring open, pinky below/closed (3vs4 distinction)
4. ROCK: Index+pinky open, middle+ring closed, 3-layer validation
5. GUN: Index+middle open, L shape, horizontal position, rotation invariant
6. FINGER COUNTING: Pinky key (3vs4/5) + Thumb key (4vs5) + fallback
7. FIST: All distances short (max<0.35, avg<0.25)
8. THUMBS: Only thumb open + Y position (up/down)
9. BOZKURT: Index+pinky+thumb open, middle+ring closed

PRIORITY ORDER: 3→1→2→Rock→Gun→Fist→Thumbs→Counting→Special→Fallback
Most difficult to detect gestures are checked first.
===============================================================================
"""

# Temel kütüphaneler
from ultralytics import YOLO  # YOLO modeli için
import cv2  # Görüntü işleme için OpenCV
import numpy as np  # Sayısal işlemler için
from IPython.display import display, Javascript, Image  # Colab arayüzü için
from google.colab.patches import cv2_imshow  # Colab'da görüntü gösterimi için
from google.colab.output import eval_js  # Javascript kodunu çalıştırmak için
from base64 import b64decode, b64encode  # Görüntü kodlama/çözme için
import PIL  # Görüntü işleme için Python Imaging Library
import io  # Giriş/çıkış işlemleri için
import html  # HTML işlemleri için
import time  # Zaman işlemleri için
import shutil  # Dosya işlemleri için

# Global model değişkeni
model = None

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

def js_to_image(js_reply):
    """
    Javascript'ten gelen kamera görüntüsünü numpy dizisine dönüştürür
    
    Args:
        js_reply: Javascript'ten gelen base64 kodlu görüntü verisi
        
    Returns:
        numpy.ndarray: Görüntü verisi
    """
    image_bytes = b64decode(js_reply.split(',')[1])
    image = PIL.Image.open(io.BytesIO(image_bytes))
    return np.array(image)

def bbox_to_bytes(bbox_array):
    """
    Numpy dizisindeki görüntüyü base64 kodlu byte dizisine dönüştürür
    
    Args:
        bbox_array: Görüntü verisi içeren numpy dizisi
        
    Returns:
        str: Base64 kodlanmış görüntü verisi
    """
    bbox_PIL = PIL.Image.fromarray(bbox_array, 'RGB')
    iobuf = io.BytesIO()
    bbox_PIL.save(iobuf, format='jpeg')
    bbox_bytes = 'data:image/jpeg;base64,{}'.format((str(b64encode(iobuf.getvalue()), 'utf-8')))
    return bbox_bytes

def start_webcam_stream():
    """
    Google Colab'da surekli webcam akisi baslatir
    
    Returns:
        Javascript objesi: Surekli video akisi icin
    """
    js = Javascript('''
        async function startWebcamStream() {
            // HTML elementlerini olustur
            const video = document.createElement('video');
            const canvas = document.createElement('canvas');
            const captureButton = document.createElement('button');
            const stopButton = document.createElement('button');
            const output = document.createElement('div');
            
            // Buton ayarlari
            captureButton.textContent = 'Hareket Tanima BASLAT';
            stopButton.textContent = 'DURDUR';
            captureButton.style.background = '#4CAF50';
            stopButton.style.background = '#f44336';
            captureButton.style.color = 'white';
            stopButton.style.color = 'white';
            captureButton.style.padding = '10px 20px';
            stopButton.style.padding = '10px 20px';
            captureButton.style.margin = '10px';
            stopButton.style.margin = '10px';
            captureButton.style.border = 'none';
            stopButton.style.border = 'none';
            captureButton.style.borderRadius = '5px';
            stopButton.style.borderRadius = '5px';
            captureButton.style.fontSize = '16px';
            stopButton.style.fontSize = '16px';
            
            // Video ayarlari
            video.style.display = 'block';
            video.style.width = '640px';
            video.style.height = '480px';
            video.style.border = '2px solid #4CAF50';
            video.style.borderRadius = '10px';
            
            // Canvas ayarlari (goruntulenmez)
            canvas.width = 640;
            canvas.height = 480;
            canvas.style.display = 'none';
            
            // Kamera erisimi
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480, facingMode: 'user' }
            });

            // Elementleri sayfaya ekle
            document.body.appendChild(video);
            document.body.appendChild(captureButton);
            document.body.appendChild(stopButton);
            document.body.appendChild(canvas);
            document.body.appendChild(output);

            // Video akisini baslat
            video.srcObject = stream;
            await video.play();

            let isCapturing = false;
            let captureInterval;
            
            // Frame yakalama fonksiyonu
            function captureFrame() {
                const context = canvas.getContext('2d');
                context.drawImage(video, 0, 0, canvas.width, canvas.height);
                const imageData = canvas.toDataURL('image/jpeg', 0.8);
                
                // Veriyi Python'a gonder
                google.colab.kernel.invokeFunction('process_frame', [imageData], {});
            }
            
            // Baslat butonu
            captureButton.onclick = () => {
                if (!isCapturing) {
                    isCapturing = true;
                    captureButton.textContent = 'Hareket Tanima CALISIYOR...';
                    captureButton.style.background = '#FF9800';
                    
                    // Her 100ms'de bir frame yakala (10 FPS)
                    captureInterval = setInterval(captureFrame, 100);
                }
            };
            
            // Dur butonu
            stopButton.onclick = () => {
                if (isCapturing) {
                    isCapturing = false;
                    clearInterval(captureInterval);
                    captureButton.textContent = 'Hareket Tanima BASLAT';
                    captureButton.style.background = '#4CAF50';
                }
                
                // Kamerayi kapat
                stream.getTracks().forEach(track => track.stop());
                document.body.removeChild(video);
                document.body.removeChild(captureButton);
                document.body.removeChild(stopButton);
                document.body.removeChild(canvas);
                document.body.removeChild(output);
            };
            
            return 'Webcam baslatildi. BASLAT butonuna basin.';
        }
        ''')
    return js

def process_frame(image_data):
    """
    Javascript'ten gelen her frame'i isler
    
    Args:
        image_data: Base64 kodlu goruntu verisi
    """
    try:
        # Goruntuyu numpy array'e donustur
        frame = js_to_image(image_data)
        
        # Goruntu kalitesini artir
        frame = cv2.convertScaleAbs(frame, alpha=1.2, beta=30)
        
        # YOLO ile el tespiti ve keypoint cikarimi
        results = model(frame, conf=0.5, imgsz=640, verbose=False)
        
        # Tespit edilen her el icin islem yap
        for result in results:
            if result.keypoints is not None:
                for keypoint in result.keypoints.data:
                    kpts = keypoint.cpu().numpy()
                    
                    if len(kpts) >= 21:  # El icin 21 keypoint gerekli
                        keypoints_2d = kpts[:21, :2]  # Sadece x,y koordinatlari
                        
                        # Hareketi siniflandir
                        gesture = gesture_classifier(keypoints_2d)
                        
                        # Eger bir hareket tespit edildiyse
                        if gesture != "none":
                            # El merkezini hesapla
                            center_x = int(np.mean(keypoints_2d[:, 0]))
                            center_y = int(np.mean(keypoints_2d[:, 1]))
                            
                            # Hareket adini goster
                            draw_gesture_text(frame, gesture, (center_x, center_y - 50))
                            
                            # Konsola yazdir
                            print(f"Tespit edilen hareket: {gesture}")
        
        # Keypoint'leri ciz
        annotated_frame = results[0].plot() if results else frame
        
        # Sonucu base64'e donustur ve goster
        result_image = bbox_to_bytes(annotated_frame)
        
        # Goruntuyu guncelle (opsiyonel)
        display(Image(data=b64decode(result_image.split(',')[1])))
        
    except Exception as e:
        print(f"Frame isleme hatasi: {e}")

def count_open_fingers(keypoints, threshold=0.5):
    """
    El üzerindeki açık parmakları sayar
    
    Args:
        keypoints: El üzerindeki nokta koordinatları
        threshold: Parmak açıklığı eşik değeri (varsayılan: 0.5)
        
    Returns:
        list: Açık parmakların indeksleri
    """
    wrist = keypoints[0]  # Bilek noktası
    tips = [keypoints[4], keypoints[8], keypoints[12], keypoints[16], keypoints[20]]  # Parmak uçları
    palm_length = np.linalg.norm(keypoints[8] - keypoints[20])  # El genişliği
    open_fingers = []
    
    # Her parmak için açıklık kontrolü
    for i, tip in enumerate(tips):
        distance = np.linalg.norm(tip - wrist)
        if distance > threshold * palm_length:
            open_fingers.append(i)  # 0:Başparmak, 1:İşaret, 2:Orta, 3:Yüzük, 4:Serçe
    return open_fingers

def draw_gesture_text(frame, gesture, position):
    """Hareket adini ekranda gosterir"""
    gesture_names = {
        "thumbs_up": "thumbs up",
        "thumbs_down": "thumbs down", 
        "fist": "yumruk",
        "bozkurt": "bozkurt",
        "rock": "rock",
        "hand_gun": "hand gun",
        "1": "bir",
        "2": "iki", 
        "3": "uc",
        "4": "dort",
        "5": "bes",
        "none": "bilinmeyen"
    }
    
    text = gesture_names.get(gesture, gesture)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    color = (0, 255, 0)  # Yesil
    thickness = 2
    
    # Arka plan kutusu
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    cv2.rectangle(frame, (position[0]-5, position[1]-text_size[1]-10), 
                  (position[0]+text_size[0]+5, position[1]+5), (0, 0, 0), -1)
    
    cv2.putText(frame, text, position, font, font_scale, color, thickness)

def gesture_classifier(keypoints):
    """
    El hareketlerini siniflandirir - Gelismis versiyon
    
    Args:
        keypoints: El uzerindeki nokta koordinatlari
        
    Returns:
        str: Tespit edilen hareket ("none" veya hareket adi)
    """
    if len(keypoints) < 21:
        return "none"
    
    # Koordinat sistemini normalize et
    frame_width = 1280   # Webcam genisligi
    frame_height = 720   # Webcam yuksekligi
    normalized_keypoints = keypoints.copy()
    normalized_keypoints[:, 0] = keypoints[:, 0] / frame_width  # X koordinatlari
    normalized_keypoints[:, 1] = keypoints[:, 1] / frame_height # Y koordinatlari
    
    # Onemli noktalari al
    wrist = normalized_keypoints[0]       # Bilek noktasi
    thumb_tip = normalized_keypoints[4]   # Basparmak ucu
    index_tip = normalized_keypoints[8]   # Isaret parmagi ucu
    middle_tip = normalized_keypoints[12] # Orta parmak ucu
    ring_tip = normalized_keypoints[16]   # Yuzuk parmagi ucu
    pinky_tip = normalized_keypoints[20]  # Serce parmagi ucu
    
    # Parmak uclarinin bilekten uzakliklarini hesapla
    thumb_distance = np.linalg.norm(thumb_tip - wrist)
    index_distance = np.linalg.norm(index_tip - wrist)
    middle_distance = np.linalg.norm(middle_tip - wrist)
    ring_distance = np.linalg.norm(ring_tip - wrist)
    pinky_distance = np.linalg.norm(pinky_tip - wrist)
    
    # Istatistiksel hesaplamalar
    all_distances = [thumb_distance, index_distance, middle_distance, ring_distance, pinky_distance]
    other_distances = [index_distance, middle_distance, ring_distance, pinky_distance]
    max_distance = max(all_distances)      # En uzun mesafe
    avg_distance = np.mean(all_distances)  # Ortalama mesafe
    others_avg = np.mean(other_distances)  # Diger parmaklar ortalamasi
    
    # Basparmak pozisyonu
    thumb_y_diff = thumb_tip[1] - wrist[1]
    
    # ONCELIK 0: UC PARMAK TESPITI - OZEL KONTROL
    def is_three_fingers_gesture(keypoints_norm):
        """Uc parmak isaretini tespit eder"""
        # Parmak uclari
        thumb_tip = keypoints_norm[4]
        index_tip = keypoints_norm[8]
        middle_tip = keypoints_norm[12]
        ring_tip = keypoints_norm[16]
        pinky_tip = keypoints_norm[20]
        
        # Bilek
        wrist = keypoints_norm[0]
        
        # Orta eklemler (kullanilmiyor ama mevcut)
        index_pip = keypoints_norm[6]
        middle_pip = keypoints_norm[10]
        ring_pip = keypoints_norm[14]
        pinky_pip = keypoints_norm[18]
        
        # Mesafeler - bilekten parmak ucuna olan uzaklik
        thumb_wrist_dist = np.linalg.norm(thumb_tip - wrist)
        index_wrist_dist = np.linalg.norm(index_tip - wrist)
        middle_wrist_dist = np.linalg.norm(middle_tip - wrist)
        ring_wrist_dist = np.linalg.norm(ring_tip - wrist)
        pinky_wrist_dist = np.linalg.norm(pinky_tip - wrist)
        
        # Y pozisyonlari (ekranda yukari = dusuk deger)
        index_y = index_tip[1]
        middle_y = middle_tip[1]
        ring_y = ring_tip[1]
        pinky_y = pinky_tip[1]
        thumb_y = thumb_tip[1]
        wrist_y = wrist[1]
        
        # Parmakların X pozisyonlari
        index_x = index_tip[0]
        middle_x = middle_tip[0]
        ring_x = ring_tip[0]
        
        # 3 parmak isaretinin ozellikleri:
        # 1. Isaret, orta ve yuzuk parmaklari acik (yukari dogru)
        # 2. Basparmak ve serce parmak kapali
        index_open = index_wrist_dist > 0.20 and index_y < wrist_y - 0.03
        middle_open = middle_wrist_dist > 0.20 and middle_y < wrist_y - 0.03
        ring_open = ring_wrist_dist > 0.20 and ring_y < wrist_y - 0.03
        
        # Basparmak ve serce parmak kapali
        thumb_closed = thumb_wrist_dist < 0.37 or thumb_y > wrist_y - 0.05
        pinky_closed = pinky_wrist_dist < 0.42 or pinky_y > wrist_y - 0.05
        
        # Acik parmaklarin y pozisyonlari benzer olmali
        y_diff_threshold = 0.15
        y_positions_similar = (
            abs(index_y - middle_y) < y_diff_threshold and
            abs(middle_y - ring_y) < y_diff_threshold and
            abs(index_y - ring_y) < y_diff_threshold
        )
        
        # Parmaklar arasi X mesafesi kontrolu (yan yana olma durumu)
        x_distance_close = (
            abs(index_x - middle_x) < 0.12 and
            abs(middle_x - ring_x) < 0.12 and
            abs(index_x - ring_x) < 0.22
        )
        
        # Serce parmak pozisyonu kontrolu - 3 ve 4 parmak arasindaki en onemli fark
        pinky_below_others = (
            pinky_y > index_y + 0.05 and
            pinky_y > middle_y + 0.05 and
            pinky_y > ring_y + 0.05
        )
        
        return ((index_open and middle_open and ring_open and 
                thumb_closed and pinky_closed and 
                y_positions_similar and x_distance_close) or
                (index_open and middle_open and ring_open and
                 pinky_below_others))
    
    # ONCELIK 0.5: IKI PARMAK TESPITI - OZEL KONTROL
    def is_two_fingers_gesture(keypoints_norm):
        """Iki parmak isaretini tespit eder"""
        # Parmak uclari
        thumb_tip = keypoints_norm[4]
        index_tip = keypoints_norm[8]
        middle_tip = keypoints_norm[12]
        ring_tip = keypoints_norm[16]
        pinky_tip = keypoints_norm[20]
        wrist = keypoints_norm[0]
        
        # Mesafeler
        thumb_wrist_dist = np.linalg.norm(thumb_tip - wrist)
        index_wrist_dist = np.linalg.norm(index_tip - wrist)
        middle_wrist_dist = np.linalg.norm(middle_tip - wrist)
        ring_wrist_dist = np.linalg.norm(ring_tip - wrist)
        pinky_wrist_dist = np.linalg.norm(pinky_tip - wrist)
        
        # Y pozisyonlari
        index_y = index_tip[1]
        middle_y = middle_tip[1]
        ring_y = ring_tip[1]
        pinky_y = pinky_tip[1]
        thumb_y = thumb_tip[1]
        wrist_y = wrist[1]
        
        # X pozisyonlari
        index_x = index_tip[0]
        middle_x = middle_tip[0]
        
        # 2 parmak isaretinin ozellikleri:
        # 1. Isaret ve orta parmaklar acik (yukari dogru)
        # 2. Yuzuk parmak, basparmak ve serce parmak kapali
        index_open = index_wrist_dist > 0.20 and index_y < wrist_y - 0.03
        middle_open = middle_wrist_dist > 0.20 and middle_y < wrist_y - 0.03
        
        # Diger parmaklar kapali
        ring_closed = ring_wrist_dist < 0.25 or ring_y > middle_y + 0.05
        thumb_closed = thumb_wrist_dist < 0.37 or thumb_y > wrist_y - 0.05
        pinky_closed = pinky_wrist_dist < 0.42 or pinky_y > wrist_y - 0.05
        
        # Isaret ve orta parmak y pozisyonlari benzer olmali
        y_diff_threshold = 0.15
        y_positions_similar = abs(index_y - middle_y) < y_diff_threshold
        
        # Isaret ve orta parmak x mesafesi yakin olmali
        x_distance_close = abs(index_x - middle_x) < 0.15
        
        return (index_open and middle_open and 
                ring_closed and thumb_closed and pinky_closed and 
                y_positions_similar and x_distance_close)
    
    # ONCELIK 0.25: BIR PARMAK TESPITI - OZEL KONTROL
    def is_one_finger_gesture(keypoints_norm):
        """Bir parmak isaretini tespit eder - Daha esnek versiyon"""
        wrist = keypoints_norm[0]
        thumb_tip = keypoints_norm[4]
        index_tip = keypoints_norm[8]
        middle_tip = keypoints_norm[12]
        ring_tip = keypoints_norm[16]
        pinky_tip = keypoints_norm[20]
        
        # TEMEL MESAFE KONTROLU - daha esnek
        index_dist = np.linalg.norm(index_tip - wrist)
        index_extended = index_dist > 0.12  # Daha dusuk threshold
        
        # ISARET PARMAGI KONTROLU
        other_tips = [middle_tip, ring_tip, pinky_tip, thumb_tip]
        height_ok = check_finger_height_difference(index_tip, other_tips, wrist)
        
        # Diger parmaklarin kontrolu - daha esnek
        others_closed = check_other_fingers_closed(keypoints_norm)
        
        # Yon kontrolu - daha esnek
        direction_vector = index_tip - wrist
        pointing_up = direction_vector[1] < -0.1  # Yukari yonlu olmasi yeterli
        
        # Isaret parmagi digerlerinden uzun mu?
        other_lengths = [
            np.linalg.norm(tip - wrist) for tip in [middle_tip, ring_tip, pinky_tip, thumb_tip]
        ]
        is_longest = index_dist > max(other_lengths) * 0.8  # %80 oraninda uzun olmasi yeterli
        
        # Iki parmak isaretinden ayirt etme
        not_two_fingers = not (
            np.linalg.norm(middle_tip - wrist) > index_dist * 0.8 and  # %80 oraninda
            abs(index_tip[1] - middle_tip[1]) < 0.1  # Daha genis tolerans
        )
        
        # FINAL KARAR - Daha esnek kombinasyon
        basic_conditions = (
            index_extended and  # Isaret parmagi acik
            others_closed and  # Digerleri cogunlukla kapali
            (height_ok or is_longest)  # Ya yukarida ya da en uzun
        )
        
        # En az birinin saglanmasi yeterli
        position_conditions = [
            pointing_up,        # Yukari dogru
            height_ok,         # Yukseklik uygun
            is_longest         # En uzun parmak
        ]
        
        return (
            basic_conditions and
            not_two_fingers and
            sum(position_conditions) >= 1  # En az biri saglanmali
        )
    
    # EKSTRA: DORT PARMAK vs UC PARMAK AYRIMI ICIN OZEL KONTROL
    # Eger 4 parmak gibi gorunuyorsa ama serce parmak belirgin sekilde kapaliysa, 3 parmaktir
    def is_three_not_four(keypoints_norm):
        """4 parmak gibi gorunen ama aslinda 3 parmak olan durumları tespit eder"""
        # Parmak uclari
        index_tip = keypoints_norm[8]
        middle_tip = keypoints_norm[12]
        ring_tip = keypoints_norm[16]
        pinky_tip = keypoints_norm[20]
        wrist = keypoints_norm[0]
        
        # Y pozisyonlari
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
        
        # Ana 3 parmak acik
        main_fingers_open = (
            index_dist > 0.20 and middle_dist > 0.20 and ring_dist > 0.20 and
            index_y < wrist_y and middle_y < wrist_y and ring_y < wrist_y
        )
        
        # Serce parmak digerlerinden belirgin sekilde farkli
        pinky_different = (
            # Serce parmak digerlerinden daha asagida
            (pinky_y > index_y + 0.05 and pinky_y > middle_y + 0.05 and pinky_y > ring_y + 0.05) or
            # Serce parmak digerlerinden daha kisa
            (pinky_dist < index_dist * 0.7 and pinky_dist < middle_dist * 0.7 and pinky_dist < ring_dist * 0.7)
        )
        
        return main_fingers_open and pinky_different
    
    # OZEL ROCK ISARETI TESPITI
    def is_rock_gesture(keypoints_norm):
        """
        Rock (Metal) isareti tespit fonksiyonu
        
        Rock isaretinin ozellikleri:
        - Isaret parmagi yukari acik
        - Serce parmagi yukari acik  
        - Orta parmak kapali/asagida
        - Yuzuk parmagi kapali/asagida
        - Basparmak genellikle kapali veya acik olabilir
        - Isaret ve serce arasinda mesafe olmali (acilma)
        """
        
        # Parmak noktalari - MediaPipe 21 keypoint sistemi
        thumb_tip = keypoints_norm[4]    # Basparmak ucu (keypoint 4)
        index_tip = keypoints_norm[8]    # Isaret parmagi ucu (keypoint 8) 
        middle_tip = keypoints_norm[12]  # Orta parmak ucu (keypoint 12)
        ring_tip = keypoints_norm[16]    # Yuzuk parmagi ucu (keypoint 16)
        pinky_tip = keypoints_norm[20]   # Serce parmagi ucu (keypoint 20)
        wrist = keypoints_norm[0]        # Bilek merkezi (keypoint 0)
        
        # Mesafe hesaplamalari - Her parmak ucunun bilekten uzakligi
        thumb_dist = np.linalg.norm(thumb_tip - wrist)
        index_dist = np.linalg.norm(index_tip - wrist)
        middle_dist = np.linalg.norm(middle_tip - wrist)
        ring_dist = np.linalg.norm(ring_tip - wrist)
        pinky_dist = np.linalg.norm(pinky_tip - wrist)
        
        # Temel rock kriterleri - Isaret ve serce parmak acik olmali
        index_extended = index_dist > 0.12  # Dusuruldu
        pinky_extended = pinky_dist > 0.12  # Dusuruldu
        
        # Orta parmaklar kapali olmali - Rock'un en kritik ozelligi
        middle_shortened = middle_dist < max(index_dist, pinky_dist) * 0.85  # Daha esnek
        ring_shortened = ring_dist < max(index_dist, pinky_dist) * 0.85  # Daha esnek
        
        # Y koordinat pozisyonlari - Parmaklarin yukari/asagi konumu
        index_y = index_tip[1]
        pinky_y = pinky_tip[1]
        middle_y = middle_tip[1]
        ring_y = ring_tip[1]
        thumb_y = thumb_tip[1]
        
        # Pozisyon kontrolu - Orta parmaklar asagida mi?
        middle_below = middle_y > min(index_y, pinky_y) + 0.03
        ring_below = ring_y > min(index_y, pinky_y) + 0.03
        
        # Basparmak durumu - Rock'ta genellikle kapali veya notr
        thumb_status = thumb_dist < index_dist * 1.0 or thumb_y > index_y
        
        # Parmaklar arasi mesafe - Isaret ve serce acilmis olmali
        index_pinky_distance = np.linalg.norm(index_tip - pinky_tip)
        fingers_well_spread = index_pinky_distance > 0.15  # Dusuruldu
        
        # Basparmak-serce genislik kontrolu - Elin genel acilma durumu
        thumb_pinky_distance = np.linalg.norm(thumb_tip - pinky_tip)
        thumb_pinky_spread = thumb_pinky_distance > 0.05  # Cok daha kolay
        
        # Yatay acilma kontrolu - X ekseni boyunca acilma
        index_pinky_x_spread = abs(index_tip[0] - pinky_tip[0])
        good_horizontal_spread = index_pinky_x_spread > 0.06  # Daha kolay
        
        # Uzunluk benzerligi - Isaret ve serce benzer uzunlukta olmali
        length_similar = abs(index_dist - pinky_dist) < 0.18
        
        # Diger gesture'lardan ayrim - Karismaması icin
        distinct_from_one = not (index_dist > pinky_dist * 1.6 and pinky_dist < 0.18)
        distinct_from_three = not (index_dist > 0.22 and middle_dist > 0.22 and ring_dist > 0.22 and pinky_dist < 0.12)
        
        # Uc katmanli dogrulama sistemi
        # KATMAN 1: TEMEL ROCK SARTLARI
        basic_rock_shape = (
            index_extended and pinky_extended and 
            distinct_from_one and distinct_from_three
        )
        
        # KATMAN 2: ZORUNLU CORE VALIDASYON
        core_validation = (
            middle_shortened and ring_shortened
        )
        
        # KATMAN 3: EK VALIDASYON (En az 1 tanesi gerekli)
        additional_validation = (
            fingers_well_spread or
            length_similar or
            (thumb_pinky_spread and good_horizontal_spread) or
            (thumb_status and (middle_below or ring_below))
        )
        
        # Final karar - 3 katmanin hepsi gecmeli
        return basic_rock_shape and core_validation and additional_validation
    
    # OZEL TABANCA POZU TESPITI
    def is_gun_gesture(keypoints_norm):
        """Tabanca pozu tespit fonksiyonu - Gelismis versiyon"""
        # Parmak uclari
        thumb_tip = keypoints_norm[4]
        index_tip = keypoints_norm[8]
        middle_tip = keypoints_norm[12]
        ring_tip = keypoints_norm[16]
        pinky_tip = keypoints_norm[20]
        wrist = keypoints_norm[0]
        
        # Mesafeler - daha hassas threshold'lar
        thumb_dist = np.linalg.norm(thumb_tip - wrist)
        index_dist = np.linalg.norm(index_tip - wrist)
        middle_dist = np.linalg.norm(middle_tip - wrist)
        ring_dist = np.linalg.norm(ring_tip - wrist)
        pinky_dist = np.linalg.norm(pinky_tip - wrist)
        
        # Temel parmak durumlari - Daha hassas kontroller
        index_definitely_extended = index_dist > 0.18  # Isaret parmagi kesinlikle acik
        middle_extended = middle_dist > 0.16           # Orta parmak acik (daha esnek)
        ring_closed = ring_dist < 0.25                 # Yuzuk parmak kapali (daha sikii)
        pinky_closed = pinky_dist < 0.25               # Serce parmak kapali (daha sikii)
        
        # Basparmak kontrolu
        thumb_ok = check_thumb_position(thumb_tip, wrist, index_tip)
        
        # Yatay pozisyon kontrolu
        horizontal_ok = check_horizontal_position(index_tip, middle_tip, wrist)
        
        # L sekli kontrolu
        l_shape_ok = improved_l_shape_check(thumb_tip, index_tip, wrist)
        
        # Rotasyon kontrolu
        rotation_ok = check_rotation_invariant(keypoints_norm)
        
        # Y pozisyon kontrolu - Daha hassas
        y_positions_ok = (
            abs(index_tip[1] - middle_tip[1]) < 0.1 and  # Isaret ve orta parmak benzer seviyede
            ring_tip[1] > index_tip[1] + 0.05 and        # Yuzuk parmak daha asagida
            pinky_tip[1] > index_tip[1] + 0.05           # Serce parmak daha asagida
        )
        
        # Temel kosullar
        basic_conditions = (
            index_definitely_extended and     # Isaret parmagi kesinlikle acik
            middle_extended and              # Orta parmak acik
            ring_closed and                  # Yuzuk parmak kapali
            pinky_closed                     # Serce parmak kapali
        )
        
        # Gelismis kosullar - En az ikisinin saglanmasi gerekiyor
        advanced_conditions = [
            horizontal_ok,    # Yatay pozisyon
            l_shape_ok,      # L sekli
            thumb_ok,        # Basparmak pozisyonu
            rotation_ok,     # Rotasyon invariant kontrol
            y_positions_ok   # Y pozisyonlari uygun
        ]
        
        advanced_conditions_met = sum(advanced_conditions) >= 2
        
        # Thumbs up'tan ayrim
        not_thumbs_up = not (
            thumb_dist > 0.25 and
            index_dist < 0.2 and
            abs(index_tip[0] - wrist[0]) < 0.08
        )
        
        # "Bir" parmaktan ayrim
        not_one_finger = not (
            index_dist > middle_dist * 1.5 and
            middle_dist < 0.2 and
            abs(index_tip[1] - middle_tip[1]) > 0.1
        )
        
        # Final karar
        return (
            basic_conditions and          # Temel parmak durumlari dogru
            advanced_conditions_met and   # Gelismis kosullardan en az ikisi saglaniyor
            not_thumbs_up and            # Thumbs up degil
            not_one_finger               # "Bir" parmak degil
        )
    
    # HAREKET SINIFLANDIRMA SIRASI
    
    # 1. Uc parmak ozel kontrolu
    if is_three_fingers_gesture(normalized_keypoints):
        return "3"
    
    # 2. Bir parmak ozel kontrolu
    if is_one_finger_gesture(normalized_keypoints):
        return "1"
    
    # 3. Iki parmak ozel kontrolu
    if is_two_fingers_gesture(normalized_keypoints):
        return "2"
    
    # EKSTRA: Eger 4 parmak gibi gorunuyorsa ama aslinda 3 parmaksa
    if is_three_not_four(normalized_keypoints):
        return "3"
    
    # 4. Rock isareti kontrolu
    if is_rock_gesture(normalized_keypoints):
        return "rock"
    
    # 5. Tabanca pozu kontrolu
    if is_gun_gesture(normalized_keypoints):
        return "hand_gun"
    
    # 6. Yumruk kontrolu
    if max_distance < 0.35 and avg_distance < 0.25:
        return "fist"
    
    # 7. Basparmak hareketleri
    others_open_count = sum(1 for d in other_distances if d > 0.35)
    if others_open_count <= 1 and thumb_distance > 0.3:
        if thumb_y_diff < -0.03:  # Basparmak yukarida
            return "thumbs_up"
        elif thumb_y_diff > 0.03:  # Basparmak asagida
            return "thumbs_down"
    
    # 8. 2 PARMAK ICIN NET AYIRIM
    if (index_distance > 0.28 and middle_distance > 0.28 and  # Isaret ve orta parmak acik
        ring_distance < 0.30 and  # YUZUK PARMAK KAPALI - 3 parmaktan ayrim icin kritik
        thumb_distance < 0.7 and pinky_distance < 0.28):  # Pinky threshold biraz artirildi
        return "2"
    
    # 9. MUKEMMEL PARMAK SAYMA SISTEMI (PINKY ANAHTARI + FALLBACK)
    
    # Temel threshold'lar
    thumb_others_ratio = thumb_distance / others_avg if others_avg > 0 else 0
    
    # STEP 1: Pinky ile 3 vs 4/5 ayrimi - KONSERVATIF AYAR
    if pinky_distance < 0.40:  # Serce parmak kapali
        # PINKY KAPALI → 3 PARMAK (Index+Middle+Ring acik)
        if (index_distance > 0.28 and middle_distance > 0.28 and 
            ring_distance > 0.28 and  # YUZUK PARMAK ACIK - 3 parmak icin onemli ozellik
            thumb_distance < 0.32):  # Basparmak kapali
            return "3"
    
    elif pinky_distance > 0.35:  # Serce parmak acik
        # PINKY ACIK → 4 veya 5 parmak
        
        # STEP 2: Thumb ile 4 vs 5 ayrimi
        if thumb_distance < 0.28:  # Basparmak kapali
            # THUMB KAPALI → 4 PARMAK (Index+Middle+Ring+Pinky acik)
            if (index_distance > 0.28 and middle_distance > 0.28 and
                ring_distance > 0.28):  # Ana parmaklar acik
                return "4"
        
        elif thumb_distance > 0.28:  # Basparmak acik
            # THUMB ACIK → 5 PARMAK (Tumu acik)
            if (index_distance > 0.28 and middle_distance > 0.28 and
                ring_distance > 0.28):  # Ana parmaklar acik
                return "5"
    
    # 10. FALLBACK BASIT SISTEM (Eger PINKY sistemi calismazsa)
    
    # Temel acik/kapali tanimlari - KONSERVATIF THRESHOLD'LAR
    thumb_open = thumb_distance > 0.35
    index_open = index_distance > 0.32  # Daha konservatif
    middle_open = middle_distance > 0.35
    ring_open = ring_distance > 0.35
    pinky_open = pinky_distance > 0.45  # Cok az daha kolay
    
    # Index, Middle, Ring (ana 3 parmak) durumu
    main_fingers_open = index_open and middle_open and ring_open
    
    if main_fingers_open:
        # Ana 3 parmak acik - simdi thumb ve pinky'ye bakiyoruz
        
        if thumb_open and pinky_open:
            # 5 PARMAK: Tumu acik
            return "5"
        elif thumb_open and not pinky_open:
            # 4 PARMAK: Bas parmak acik, serce kapali (ama ana 3'u acik)
            return "4"
        elif not thumb_open and pinky_open:
            # 4 PARMAK: Serce acik, bas parmak kapali (ama ana 3'u acik)  
            return "4"
        elif not thumb_open and not pinky_open:
            # 3 PARMAK: Sadece ana 3 parmak acik
            return "3"
    
    # 11. DIGER PARMAK KOMBINASYONLARI
    open_fingers = []
    threshold = 0.35
    
    tips = [thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip]
    for i, tip in enumerate(tips):
        distance = np.linalg.norm(tip - wrist)
        if distance > threshold:
            open_fingers.append(i)
    
    total_open = len(open_fingers)
    
    # 2 parmak icin fallback (ozel durum kontrolu)
    if total_open == 2:
        # Isaret ve orta parmak mi acik?
        if 1 in open_fingers and 2 in open_fingers:
            return "2"
        # Isaret ve serce parmak acik mi? (Rock isareti)
        elif 1 in open_fingers and 4 in open_fingers:
            # Ek dogrulama kontrolu - orta ve yuzuk parmaklar kapali olmali, daha yuksek threshold
            middle_closed = np.linalg.norm(middle_tip - wrist) < 0.32
            ring_closed = np.linalg.norm(ring_tip - wrist) < 0.32
            
            # Isaret ve serce parmaklar arasindaki mesafe (acilma) - daha dusuk threshold
            index_pinky_distance = np.linalg.norm(index_tip - pinky_tip)
            fingers_spread = index_pinky_distance > 0.15
            
            # Isaret ve serce parmaklar acik, orta ve yuzuk kapali ve arada mesafe var
            if (middle_closed and ring_closed and fingers_spread) or (1 in open_fingers and 4 in open_fingers and not 0 in open_fingers and not 2 in open_fingers and not 3 in open_fingers):
                return "rock"
            
        # Diger 2 parmak kombinasyonlari
        return "2"
    elif total_open == 1:
        return "1"
    
    # 12. Bozkurt isareti
    index_open_boz = index_distance > 0.4      # Isaret parmagi acik
    pinky_open_boz = pinky_distance > 0.4      # Serce parmagi acik
    thumb_open_boz = thumb_distance > 0.3      # Basparmak acik
    middle_ring_closed = middle_distance < 0.3 and ring_distance < 0.3  # Orta parmaklar kapali
    if index_open_boz and pinky_open_boz and thumb_open_boz and middle_ring_closed:
        return "bozkurt"
    
    # 13. Rock: Index ve Pinky acik, thumb kapali, ortadakiler kapali  
    thumb_closed_rock = thumb_distance < 0.40
    index_open_rock = index_distance > 0.25
    pinky_open_rock = pinky_distance > 0.25
    middle_ring_closed_rock = middle_distance < 0.35 and ring_distance < 0.35
    
    # Rock ve 4 parmak ayrimi icin ozel kontrol
    # Rock isaretinde isaret ve serce parmaklar arasinda diger parmaklar kapalidir
    rock_vs_four = False
    if index_open_rock and pinky_open_rock:
        # Isaret ve serce parmak acik
        if middle_ring_closed_rock:
            # Orta parmaklar kapali, rock olabilir
            rock_vs_four = True
        # Isaret ve serce parmaklarin konumlarina bak
        index_y = index_tip[1]
        pinky_y = pinky_tip[1]
        middle_y = middle_tip[1]
        ring_y = ring_tip[1]
        
        # Isaret ve serce parmak arasindaki mesafe kontrolu
        index_pinky_distance = np.linalg.norm(index_tip - pinky_tip)
        distinct_spread = index_pinky_distance > 0.15
        
        # Orta parmaklar asagida mi? - daha belirgin bir asagida olma durumu
        if middle_y > min(index_y, pinky_y) + 0.05 and ring_y > min(index_y, pinky_y) + 0.05:
            rock_vs_four = True
            
        # Isaret ve serce parmak benzer uzunlukta mi?
        similar_length = abs(index_distance - pinky_distance) < 0.12
        if similar_length and distinct_spread:
            rock_vs_four = True
    
    # Rock isareti tespit kosulu - ozellikle 1 ve 3 parmak isaretinden ayirt etmeye calisiyoruz
    if (index_open_rock and pinky_open_rock and 
        (thumb_closed_rock or thumb_distance < pinky_distance * 0.8) and 
        (middle_ring_closed_rock or rock_vs_four)):
        # Bir parmak ve uc parmak isaretlerinden ayirici ek kontroller
        not_one_finger = not (index_distance > pinky_distance * 1.5 and middle_distance < 0.25 and ring_distance < 0.25)
        not_three_finger = not (middle_distance > 0.3 and ring_distance > 0.3)
        
        if not_one_finger and not_three_finger:
            return "rock"
    
    # 14. Gun: Thumb ve Index acik, digerleri kapali, L sekli (FALLBACK BASIT VERSIYON)
    thumb_open_gun = thumb_distance > 0.4
    index_open_gun = index_distance > 0.4
    others_closed = middle_distance < 0.3 and ring_distance < 0.3 and pinky_distance < 0.3
    if thumb_open_gun and index_open_gun and others_closed:
        # L sekli kontrolu (aci hesabi)
        v1 = index_tip - wrist
        v2 = thumb_tip - wrist
        cosine_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        angle = np.arccos(np.clip(cosine_angle, -1, 1)) * 180 / np.pi
        if 45 < angle < 120:
            return "hand_gun"
    
    return "none"

def main():
    """
    Ana uygulama fonksiyonu
    El hareketlerini gercek zamanli olarak tespit eder ve siniflandirir
    """
    global model  # Global model degiskeni
    
    # ADIM 1: BEST.PT DOSYASI KONTROLU
    print("=" * 60)
    print("EL HAREKET TANIMA SISTEMI")
    print("=" * 60)
    print()
    
    import os
    
    # Best.pt dosyasi Colab'da var mi kontrol et
    if os.path.exists('best.pt'):
        print("✅ best.pt dosyasi bulundu!")
        print("🎯 Kendi eğitilmiş modeliniz kullaniliyor")
        model = YOLO('best.pt')  # Colab'daki best.pt dosyasini kullan
    else:
        print("⚠️ best.pt dosyasi bulunamadi")
        print("🔄 Genel model kullaniliyor (dusuk dogruluk)")
        print("   Not: Daha yuksek dogruluk icin best.pt dosyasini Colab'a yukleyin")
        model = YOLO('yolov8n-pose.pt')  # Genel model
    
    print("=" * 60)
    
    # Baslangic mesajlari
    print("Hareket Tanima Sistemi Baslatildi!")
    print("Taninan Hareketler:")
    print("   Thumbs Up")
    print("   Thumbs Down")
    print("   Yumruk")
    print("   Bozkurt")
    print("   Rock")
    print("   Hand Gun")
    print("   1-5 Parmak Sayma")
    print()
    print("=" * 60)
    print("SUREKLI VIDEO AKISI BASLATILIYOR...")
    print("=" * 60)
    
    # Colab callback fonksiyonunu kaydet
    from google.colab import output
    output.register_callback('process_frame', process_frame)
    
    # Surekli webcam akisini baslat
    webcam_js = start_webcam_stream()
    display(webcam_js)
    
    # Javascript fonksiyonunu calistir
    result = eval_js('startWebcamStream()')
    print(result)
    
    print()
    print("📹 WEBCAM HAZIR!")
    print("▶️ 'Hareket Tanima BASLAT' butonuna basin")
    print("⏹️ Bitirmek icin 'DURDUR' butonuna basin")
    print("🖐️ Elinizi kameraya gosterin ve hareketleri deneyin!")
    
    # Sonsuz loop yerine kullanici kontrolunde
    try:
        print("\n⚠️ Notebook hucresini durdurmak icin Kernel > Interrupt kullanin")
        while True:
            time.sleep(1)  # CPU kullanımını azalt
    except KeyboardInterrupt:
        print("Sistem kapatildi!")

if __name__ == "__main__":
    main() 