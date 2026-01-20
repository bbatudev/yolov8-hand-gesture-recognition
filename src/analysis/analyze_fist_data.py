import numpy as np

def parse_yolo_line(line):
    """YOLO formatındaki satırı parse eder"""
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
    
    return keypoints

def analyze_fist_sample(keypoints, sample_name):
    """Tek bir yumruk örneğini analiz eder"""
    print(f"\n🥊 {sample_name} ANALİZİ:")
    print("="*50)
    
    if len(keypoints) < 21:
        print(f"❌ Yetersiz keypoint: {len(keypoints)}/21")
        return
    
    # Ana noktalar
    wrist = np.array(keypoints[0][:2])
    thumb_tip = np.array(keypoints[4][:2])
    index_tip = np.array(keypoints[8][:2])
    middle_tip = np.array(keypoints[12][:2])
    ring_tip = np.array(keypoints[16][:2])
    pinky_tip = np.array(keypoints[20][:2])
    
    tips = [thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip]
    finger_names = ["Başparmak", "İşaret", "Orta", "Yüzük", "Serçe"]
    
    print(f"📍 Ana Koordinatlar:")
    print(f"   Bilek: [{wrist[0]:.4f}, {wrist[1]:.4f}]")
    for name, tip in zip(finger_names, tips):
        print(f"   {name:12}: [{tip[0]:.4f}, {tip[1]:.4f}]")
    
    print(f"\n📏 Bilek'ten Mesafeler:")
    distances = []
    for name, tip in zip(finger_names, tips):
        dist = np.linalg.norm(tip - wrist)
        distances.append(dist)
        print(f"   {name:12}: {dist:.4f}")
    
    avg_distance = np.mean(distances)
    max_distance = max(distances)
    min_distance = min(distances)
    
    print(f"\n📊 İstatistikler:")
    print(f"   Ortalama mesafe: {avg_distance:.4f}")
    print(f"   Maksimum mesafe: {max_distance:.4f}")
    print(f"   Minimum mesafe: {min_distance:.4f}")
    print(f"   Standart sapma: {np.std(distances):.4f}")
    
    # Palm uzunluğu
    palm_length = np.linalg.norm(index_tip - pinky_tip)
    print(f"   Palm uzunluğu: {palm_length:.4f}")
    
    # Normalize edilmiş mesafeler (palm uzunluğuna göre)
    print(f"\n🔍 Normalize Edilmiş Mesafeler:")
    norm_distances = [d / palm_length for d in distances]
    for name, norm_dist in zip(finger_names, norm_distances):
        print(f"   {name:12}: {norm_dist:.4f}")
    
    print(f"   Norm ortalama: {np.mean(norm_distances):.4f}")
    print(f"   Norm maksimum: {max(norm_distances):.4f}")
    
    # Mevcut algoritma testleri
    print(f"\n🧪 Mevcut Algoritma Testleri:")
    
    # Test 1: Mevcut fist algoritması (distances < 0.5)
    test1 = all(d < 0.5 for d in distances)
    print(f"   Test 1 (mesafeler < 0.5): {'✅ BAŞARILI' if test1 else '❌ BAŞARISIZ'}")
    
    # Test 2: Gevşek fist (distances < 0.6)
    test2 = all(d < 0.6 for d in distances)
    print(f"   Test 2 (mesafeler < 0.6): {'✅ BAŞARILI' if test2 else '❌ BAŞARISIZ'}")
    
    # Test 3: Çok gevşek (distances < 0.7)
    test3 = all(d < 0.7 for d in distances)
    print(f"   Test 3 (mesafeler < 0.7): {'✅ BAŞARILI' if test3 else '❌ BAŞARISIZ'}")
    
    # Test 4: Normalize edilmiş (norm_distances < 1.0)
    test4 = all(nd < 1.0 for nd in norm_distances)
    print(f"   Test 4 (norm < 1.0): {'✅ BAŞARILI' if test4 else '❌ BAŞARISIZ'}")
    
    return {
        'distances': distances,
        'norm_distances': norm_distances,
        'avg_distance': avg_distance,
        'max_distance': max_distance,
        'palm_length': palm_length,
        'tests': [test1, test2, test3, test4]
    }

def main():
    """Ana analiz fonksiyonu"""
    print("🎯 YUMRUK VERİSİ ANALİZİ - 6 ÖRNEK")
    print("="*60)
    
    # Tüm 6 yumruk örneği
    fist_samples = [
        # İlk 3 örnek
        "0 0.5044642857142857 0.47098214285714285 0.5089285714285714 0.3705357142857143 0.29519474506378174 0.5139095783233643 2.0 0.3756437599658966 0.4133279025554657 2.0 0.5095468759536743 0.34118038415908813 2.0 0.6205459833145142 0.37269026041030884 2.0 0.6635928153991699 0.4692819118499756 2.0 0.6103029251098633 0.3604862689971924 2.0 0.7183323502540588 0.3327759802341461 2.0 0.6289046406745911 0.34541672468185425 2.0 0.5783358216285706 0.3630659878253937 2.0 0.6106832027435303 0.444622278213501 2.0 0.7183160185813904 0.4405883550643921 2.0 0.6071889400482178 0.4352341592311859 2.0 0.5765107274055481 0.4438811242580414 2.0 0.5870962738990784 0.5286666750907898 2.0 0.6636733412742615 0.5343872308731079 2.0 0.5576158761978149 0.5099141597747803 2.0 0.533553421497345 0.5079852938652039 2.0 0.5498920679092407 0.6128787994384766 2.0 0.6074618101119995 0.6084999442100525 2.0 0.5395281314849854 0.5807695984840393 2.0 0.5133760571479797 0.5747971534729004 2.0",
        
        "0 0.44642857142857145 0.5111607142857143 0.5 0.4419642857142857 0.24396860599517822 0.5982497930526733 2.0 0.3034374713897705 0.480319082736969 2.0 0.43631711602211 0.39885514974594116 2.0 0.5590929985046387 0.36610451340675354 2.0 0.6528014540672302 0.3388712406158447 2.0 0.5450135469436646 0.440143883228302 2.0 0.6417306065559387 0.4414882957935333 2.0 0.5607499480247498 0.4622367024421692 2.0 0.4948684573173523 0.4733588993549347 2.0 0.542933464050293 0.5236842632293701 2.0 0.6552400588989258 0.5300905108451843 2.0 0.5478070974349976 0.5322970747947693 2.0 0.48553264141082764 0.528408944606781 2.0 0.5213106870651245 0.6019372344017029 2.0 0.6149466037750244 0.6186373233795166 2.0 0.5109678506851196 0.6020599603652954 2.0 0.45747867226600647 0.5844758749008179 2.0 0.4822121262550354 0.6774968504905701 2.0 0.5401482582092285 0.6877621412277222 2.0 0.47015485167503357 0.6644040942192078 2.0 0.4302312433719635 0.6413534879684448 2.0",
        
        "0 0.4888392857142857 0.5401785714285714 0.47767857142857145 0.4017857142857143 0.44324982166290283 0.4446033835411072 2.0 0.3400858938694 0.5141633749008179 2.0 0.2988959550857544 0.5741104483604431 2.0 0.3146420121192932 0.6425908803939819 2.0 0.35558292269706726 0.6697735786437988 2.0 0.33555683493614197 0.41941916942596436 2.0 0.3820238709449768 0.6432083249092102 2.0 0.38511666655540466 0.6933339834213257 2.0 0.38867130875587463 0.6604315042495728 2.0 0.45418405532836914 0.3861388564109802 2.0 0.5038577914237976 0.6517196297645569 2.0 0.47533485293388367 0.7006134390830994 2.0 0.46709826588630676 0.6525239944458008 2.0 0.5607547163963318 0.3842734098434448 2.0 0.6110636591911316 0.6297857761383057 2.0 0.5612320899963379 0.6742961406707764 2.0 0.5341509580612183 0.6304243206977844 2.0 0.6436328291893005 0.4018944799900055 2.0 0.6854416728019714 0.5843842625617981 2.0 0.638063371181488 0.6264658570289612 2.0 0.601969838142395 0.5975503921508789 2.0",
        
        # Yeni 3 örnek
        "0 0.43973214285714285 0.49107142857142855 0.5401785714285714 0.3125 0.21659958362579346 0.5202931761741638 2.0 0.32110124826431274 0.6039637327194214 2.0 0.4559650123119354 0.6033517122268677 2.0 0.5807431936264038 0.5919954776763916 2.0 0.6685127019882202 0.5787888169288635 2.0 0.5176249742507935 0.4362028241157532 2.0 0.6416749954223633 0.5263089537620544 2.0 0.5762815475463867 0.5828621983528137 2.0 0.5146894454956055 0.5871118307113647 2.0 0.4994254410266876 0.39100438356399536 2.0 0.6084858179092407 0.4979015290737152 2.0 0.5553980469703674 0.548382043838501 2.0 0.5057457089424133 0.5509307384490967 2.0 0.47248560190200806 0.3829089105129242 2.0 0.5732069611549377 0.4835226535797119 2.0 0.5328779816627502 0.5264976024627686 2.0 0.4866565763950348 0.5323185920715332 2.0 0.4482797384262085 0.3917614817619324 2.0 0.5326300263404846 0.4701286554336548 2.0 0.5008054375648499 0.5053671598434448 2.0 0.4646981358528137 0.5146467685699463 2.0",
        
        "0 0.38392857142857145 0.45089285714285715 0.5089285714285714 0.33035714285714285 0.17715337872505188 0.4502924084663391 2.0 0.2780941426753998 0.5542795658111572 2.0 0.4028690457344055 0.5733590722084045 2.0 0.5059231519699097 0.563897430896759 2.0 0.5571733713150024 0.5465571880340576 2.0 0.48650655150413513 0.3951220214366913 2.0 0.5954864621162415 0.5109440684318542 2.0 0.5294748544692993 0.5678473114967346 2.0 0.4692181646823883 0.5642115473747253 2.0 0.4776327311992645 0.3447622060775757 2.0 0.5763135552406311 0.4696318507194519 2.0 0.5163980722427368 0.5232645869255066 2.0 0.46043598651885986 0.514611005783081 2.0 0.45913010835647583 0.33289700746536255 2.0 0.5518749356269836 0.44264763593673706 2.0 0.5046117901802063 0.4904586970806122 2.0 0.4564555585384369 0.4865017235279083 2.0 0.43920668959617615 0.3410547971725464 2.0 0.5197888016700745 0.42668434977531433 2.0 0.48497629165649414 0.46138954162597656 2.0 0.4440460801124573 0.45862340927124023 2.0",
        
        "0 0.453125 0.4799107142857143 0.5133928571428571 0.3794642857142857 0.24270683526992798 0.476650595664978 2.0 0.3536489009857178 0.5765918493270874 2.0 0.47116920351982117 0.6151046752929688 2.0 0.5836238861083984 0.627761960029602 2.0 0.6488580703735352 0.5870799422264099 2.0 0.5399280786514282 0.39813148975372314 2.0 0.6691008806228638 0.5072810649871826 2.0 0.5999366641044617 0.5530605912208557 2.0 0.5400707721710205 0.5326431393623352 2.0 0.5387515425682068 0.34714746475219727 2.0 0.6548020839691162 0.4674217402935028 2.0 0.5992646217346191 0.5134851336479187 2.0 0.5519745349884033 0.4949846565723419 2.0 0.5295578241348267 0.3348539471626282 2.0 0.640041708946228 0.44243544340133667 2.0 0.5932683348655701 0.4836609363555908 2.0 0.5459723472595215 0.46968361735343933 2.0 0.5201463103294373 0.3433605432510376 2.0 0.6095666885375977 0.42442286014556885 2.0 0.5753079652786255 0.4516925513744354 2.0 0.5338168144226074 0.4382919371128082 2.0"
    ]
    
    results = []
    
    for i, sample in enumerate(fist_samples):
        keypoints = parse_yolo_line(sample)
        result = analyze_fist_sample(keypoints, f"YUMRUK ÖRNEĞİ {i+1}")
        if result:
            results.append(result)
    
    # Genel sonuçlar
    print("\n" + "="*60)
    print("🏆 GENEL SONUÇLAR VE ÖNERİLER")
    print("="*60)
    
    if not results:
        print("❌ Hiç başarılı analiz yapılamadı!")
        return
    
    all_max_distances = [r['max_distance'] for r in results]
    all_avg_distances = [r['avg_distance'] for r in results]
    
    print(f"\n📈 Tüm Örneklerdeki Mesafeler:")
    for i, (max_dist, avg_dist) in enumerate(zip(all_max_distances, all_avg_distances)):
        print(f"   Örnek {i+1}: Max={max_dist:.4f}, Avg={avg_dist:.4f}")
    
    # İstatistikler
    overall_max = max(all_max_distances)
    overall_avg_max = np.mean(all_max_distances)
    overall_avg_avg = np.mean(all_avg_distances)
    
    print(f"\n📊 Genel İstatistikler:")
    print(f"   En yüksek max mesafe: {overall_max:.4f}")
    print(f"   Ortalama max mesafe: {overall_avg_max:.4f}")
    print(f"   Ortalama avg mesafe: {overall_avg_avg:.4f}")
    
    # Test başarı oranları
    test_names = ["< 0.5", "< 0.6", "< 0.7", "norm < 1.0"]
    print(f"\n🧪 Test Başarı Oranları:")
    for test_idx, test_name in enumerate(test_names):
        success_count = sum(1 for r in results if r['tests'][test_idx])
        success_rate = (success_count / len(results)) * 100
        print(f"   {test_name:10}: {success_count}/{len(results)} ({success_rate:.1f}%)")
    
    # Önerilen eşik değerleri
    safe_threshold = overall_max * 1.15  # %15 güvenlik marjı
    
    print(f"\n🎯 ÖNERİLEN YENİ EŞİK DEĞERLERİ:")
    print(f"   Mevcut algoritma eşiği: 0.5")
    print(f"   Gereken minimum eşik: {overall_max:.4f}")
    print(f"   Önerilen güvenli eşik: {safe_threshold:.4f}")
    print(f"   Mevcut algoritma durumu: {'✅ YETERLİ' if overall_max <= 0.5 else '❌ YETERSİZ'}")
    
    print(f"\n🔧 GÜNCELLENECEK KOD:")
    print(f"   webcam-test.py, satır ~55:")
    print(f"   Eski: if all(d < 0.5 for d in distances):")
    print(f"   Yeni: if all(d < {safe_threshold:.3f} for d in distances):")
    
    print(f"\n💡 EK ÖNERİLER:")
    if overall_max > 0.5:
        print(f"   - Yumruk tespiti şu anda %{((safe_threshold-0.5)/0.5)*100:.0f} daha gevşek olmalı")
        print(f"   - Alternative: Normalize edilmiş mesafeleri kullanın")
        print(f"   - Alternative: Ortalama mesafe kriteri ekleyin (< {overall_avg_avg*1.2:.3f})")

if __name__ == "__main__":
    main() 