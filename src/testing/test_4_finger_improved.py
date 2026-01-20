import numpy as np

def parse_yolo_line(line):
    """Parse YOLO format line"""
    parts = line.strip().split()
    
    # class, bbox
    class_id = int(parts[0])
    bbox = [float(x) for x in parts[1:5]]
    
    # keypoints (21 points, 3 values each)
    keypoints = []
    for i in range(5, min(len(parts), 5 + 21*3), 3):
        if i+2 < len(parts):
            x = float(parts[i])
            y = float(parts[i+1])
            v = float(parts[i+2])
            keypoints.append([x, y, v])
    
    return np.array(keypoints)

def analyze_thumb_curvature(keypoints):
    """Başparmağın kıvrılmasını analiz et"""
    # Ana noktalar
    wrist = keypoints[0][:2]
    thumb_cmc = keypoints[1][:2]  # Thumb CMC (base)
    thumb_mcp = keypoints[2][:2]  # Thumb MCP 
    thumb_ip = keypoints[3][:2]   # Thumb IP
    thumb_tip = keypoints[4][:2]  # Thumb TIP
    
    # Diğer parmak uçları
    index_tip = keypoints[8][:2]
    middle_tip = keypoints[12][:2]
    ring_tip = keypoints[16][:2]
    pinky_tip = keypoints[20][:2]
    
    # 1. Başparmak uzunluğu vs. mesafesi
    thumb_length = (np.linalg.norm(thumb_tip - thumb_cmc) + 
                   np.linalg.norm(thumb_ip - thumb_mcp) + 
                   np.linalg.norm(thumb_mcp - thumb_cmc))
    thumb_wrist_distance = np.linalg.norm(thumb_tip - wrist)
    
    # 2. Başparmak kıvrılma oranı
    straight_distance = np.linalg.norm(thumb_tip - thumb_cmc)
    curvature_ratio = thumb_length / straight_distance if straight_distance > 0 else 0
    
    # 3. Başparmağın diğer parmaklar ile karşılaştırması
    other_distances = [
        np.linalg.norm(index_tip - wrist),
        np.linalg.norm(middle_tip - wrist),
        np.linalg.norm(ring_tip - wrist),
        np.linalg.norm(pinky_tip - wrist)
    ]
    others_avg = np.mean(other_distances)
    thumb_others_ratio = thumb_wrist_distance / others_avg if others_avg > 0 else 0
    
    # 4. Başparmak Y pozisyonu (avuç içine kıvrılma)
    palm_center_y = np.mean([keypoints[i][1] for i in [5, 9, 13, 17]])  # MCP points
    thumb_palm_y_diff = thumb_tip[1] - palm_center_y
    
    return {
        'thumb_length': thumb_length,
        'thumb_wrist_distance': thumb_wrist_distance,
        'curvature_ratio': curvature_ratio,
        'thumb_others_ratio': thumb_others_ratio,
        'thumb_palm_y_diff': thumb_palm_y_diff,
        'others_avg': others_avg,
        'other_distances': other_distances
    }

def test_4_finger_detection(keypoints, sample_name):
    """4 parmak tespiti için gelişmiş analiz"""
    print(f"\n🤟 {sample_name} - GELİŞMİŞ ANALİZ:")
    print("="*60)
    
    analysis = analyze_thumb_curvature(keypoints)
    
    print(f"📏 Başparmak Analizi:")
    print(f"   Wrist mesafesi     : {analysis['thumb_wrist_distance']:.4f}")
    print(f"   Diğerleri ortalama : {analysis['others_avg']:.4f}")
    print(f"   Thumb/Others oranı : {analysis['thumb_others_ratio']:.4f}")
    print(f"   Kıvrılma oranı     : {analysis['curvature_ratio']:.4f}")
    print(f"   Palm Y farkı       : {analysis['thumb_palm_y_diff']:.4f}")
    
    # Mevcut 4 parmak testleri
    thumb_closed_distance = analysis['thumb_wrist_distance'] < 0.25
    others_open = sum(1 for d in analysis['other_distances'] if d > 0.35)
    
    # YENİ 4 parmak testleri
    thumb_ratio_test = analysis['thumb_others_ratio'] < 0.7  # Başparmak diğerlerinden %30 daha kısa
    thumb_curved_test = analysis['curvature_ratio'] > 1.1   # Kıvrılmış
    thumb_palm_test = abs(analysis['thumb_palm_y_diff']) < 0.05  # Palm seviyesinde
    
    print(f"\n🧪 Test Sonuçları:")
    print(f"   Mesafe testi       : {'✅' if thumb_closed_distance else '❌'} (thumb < 0.25)")
    print(f"   Diğerleri açık     : {'✅' if others_open == 4 else '❌'} ({others_open}/4)")
    print(f"   Oran testi         : {'✅' if thumb_ratio_test else '❌'} (ratio < 0.7)")
    print(f"   Kıvrılma testi     : {'✅' if thumb_curved_test else '❌'} (curve > 1.1)")
    print(f"   Palm seviye testi  : {'✅' if thumb_palm_test else '❌'} (|y_diff| < 0.05)")
    
    # Kombine 4 parmak testi
    old_4_finger = thumb_closed_distance and others_open == 4
    new_4_finger = (thumb_ratio_test or thumb_curved_test or thumb_palm_test) and others_open == 4
    
    print(f"\n🎯 SONUÇ:")
    print(f"   Eski algoritma     : {'✅ 4 PARMAK' if old_4_finger else '❌ DEĞİL'}")
    print(f"   Yeni algoritma     : {'✅ 4 PARMAK' if new_4_finger else '❌ DEĞİL'}")
    
    return {
        'old_result': old_4_finger,
        'new_result': new_4_finger,
        'analysis': analysis
    }

def main():
    """Ana test fonksiyonu"""
    print("🤟 4 PARMAK GELİŞTİRİLMİŞ TESPİT ANALİZİ")
    print("="*80)
    
    # 4 parmak örnekleri (başparmak kapalı, diğer 4 açık)
    four_finger_samples = [
        "0 0.5267857142857143 0.5424107142857143 0.42857142857142855 0.6830357142857143 0.45157039165496826 0.8421063423156738 2.0 0.36067548394203186 0.733379065990448 2.0 0.37214258313179016 0.6238514184951782 2.0 0.42217934131622314 0.560577392578125 2.0 0.46660327911376953 0.532593309879303 2.0 0.39138686656951904 0.571943461894989 2.0 0.3683977425098419 0.43300989270210266 2.0 0.35892394185066223 0.34686776995658875 2.0 0.36096256971359253 0.2831936776638031 2.0 0.4731663465499878 0.580169141292572 2.0 0.4818623661994934 0.42446714639663696 2.0 0.49042659997940063 0.32527127861976624 2.0 0.5024362802505493 0.24767401814460754 2.0 0.5401672124862671 0.6127166152000427 2.0 0.5742683410644531 0.47347721457481384 2.0 0.5971888303756714 0.38653793931007385 2.0 0.6179815530776978 0.31917861104011536 2.0 0.5892287492752075 0.6602886319160461 2.0 0.6403735876083374 0.5717918276786804 2.0 0.6716868281364441 0.5157904624938965 2.0 0.69795823097229 0.4650404155254364 2.0",
        
        "0 0.46651785714285715 0.5647321428571429 0.3169642857142857 0.5848214285714286 0.43697935342788696 0.8156496286392212 2.0 0.37432339787483215 0.7608985900878906 2.0 0.35451626777648926 0.6789849400520325 2.0 0.4188692271709442 0.623348593711853 2.0 0.4843708574771881 0.6086732745170593 2.0 0.38364940881729126 0.5562488436698914 2.0 0.37773874402046204 0.45427602529525757 2.0 0.37729114294052124 0.3902391791343689 2.0 0.3771284222602844 0.3353584110736847 2.0 0.4475470185279846 0.5512194037437439 2.0 0.4577357769012451 0.44445696473121643 2.0 0.4625121057033539 0.37732553482055664 2.0 0.4626733362674713 0.3209091126918793 2.0 0.499299019575119 0.5708615183830261 2.0 0.5257792472839355 0.47830232977867126 2.0 0.5370269417762756 0.4221338629722595 2.0 0.5413987040519714 0.37155231833457947 2.0 0.5430538654327393 0.6091294884681702 2.0 0.5666893124580383 0.5427935719490051 2.0 0.5765406489372253 0.4982658624649048 2.0 0.582362949848175 0.45832252502441406 2.0"
    ]
    
    results = []
    
    for i, sample in enumerate(four_finger_samples[:2]):  # İlk 2 örnek test
        keypoints = parse_yolo_line(sample)
        result = test_4_finger_detection(keypoints, f"ÖRNEK {i+1}")
        results.append(result)
    
    # Genel sonuçlar
    print(f"\n" + "="*80)
    print("🏆 GELİŞMİŞ 4 PARMAK TESPİT SONUÇLARI")
    print("="*80)
    
    old_success = sum(1 for r in results if r['old_result'])
    new_success = sum(1 for r in results if r['new_result'])
    
    print(f"📊 Başarı Oranları:")
    print(f"   Eski algoritma: {old_success}/{len(results)} (%{old_success/len(results)*100:.1f})")
    print(f"   Yeni algoritma: {new_success}/{len(results)} (%{new_success/len(results)*100:.1f})")
    
    if new_success > old_success:
        print(f"🎉 YENİ ALGORİTMA DAHA BAŞARILI!")
    elif new_success == old_success:
        print(f"⚖️ Her iki algoritma eşit başarılı!")
    else:
        print(f"🤔 Eski algoritma daha iyi, ayar gerekli!")

if __name__ == "__main__":
    main() 