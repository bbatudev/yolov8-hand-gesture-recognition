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

def analyze_finger_states(keypoints, sample_name):
    """3 parmak örneği için detaylı analiz"""
    print(f"\n🖖 {sample_name} - 3 PARMAK ANALİZİ:")
    print("="*60)
    
    if len(keypoints) < 21:
        print(f"❌ Insufficient keypoints: {len(keypoints)}/21")
        return None
    
    # Ana noktalar
    wrist = keypoints[0][:2]
    thumb_tip = keypoints[4][:2]
    index_tip = keypoints[8][:2]
    middle_tip = keypoints[12][:2]
    ring_tip = keypoints[16][:2]
    pinky_tip = keypoints[20][:2]
    
    # Mesafe hesaplamaları
    thumb_distance = np.linalg.norm(thumb_tip - wrist)
    index_distance = np.linalg.norm(index_tip - wrist)
    middle_distance = np.linalg.norm(middle_tip - wrist)
    ring_distance = np.linalg.norm(ring_tip - wrist)
    pinky_distance = np.linalg.norm(pinky_tip - wrist)
    
    all_distances = [thumb_distance, index_distance, middle_distance, ring_distance, pinky_distance]
    finger_names = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
    
    print(f"📏 Parmak Mesafeleri:")
    for name, distance in zip(finger_names, all_distances):
        print(f"   {name:8} : {distance:.4f}")
    
    # Açık/kapalı analizi (farklı threshold'lar)
    thresholds = [0.25, 0.3, 0.35, 0.4]
    
    print(f"\n🧪 Threshold Testleri:")
    for threshold in thresholds:
        open_fingers = []
        for i, distance in enumerate(all_distances):
            if distance > threshold:
                open_fingers.append(i)
        
        open_count = len(open_fingers)
        status = "✅ 3 PARMAK" if open_count == 3 else f"❌ {open_count} PARMAK"
        
        print(f"   Threshold {threshold:.2f}: {status} - Açık: {[finger_names[i] for i in open_fingers]}")
    
    # Beklenen 3 parmak: Index, Middle, Ring (thumb ve pinky kapalı)
    expected_open = [1, 2, 3]  # Index, Middle, Ring indices
    expected_closed = [0, 4]   # Thumb, Pinky indices
    
    print(f"\n🎯 BEKLENEN DURUM ANALİZİ:")
    print(f"   Açık olması beklenen : {[finger_names[i] for i in expected_open]}")
    print(f"   Kapalı olması beklenen: {[finger_names[i] for i in expected_closed]}")
    
    # En iyi threshold bulma
    best_threshold = None
    best_score = 0
    
    for threshold in np.arange(0.2, 0.5, 0.01):
        open_fingers = [i for i, d in enumerate(all_distances) if d > threshold]
        
        # Doğru açık parmaklar
        correct_open = sum(1 for i in expected_open if i in open_fingers)
        # Doğru kapalı parmaklar  
        correct_closed = sum(1 for i in expected_closed if i not in open_fingers)
        
        score = correct_open + correct_closed
        if score > best_score and len(open_fingers) == 3:
            best_score = score
            best_threshold = threshold
    
    if best_threshold:
        open_fingers = [i for i, d in enumerate(all_distances) if d > best_threshold]
        print(f"\n🏆 EN İYİ THRESHOLD: {best_threshold:.3f}")
        print(f"   Tespit edilen açık : {[finger_names[i] for i in open_fingers]}")
        print(f"   Başarı skoru      : {best_score}/5")
    
    # Parmak gruplama analizi
    thumb_pinky_avg = (thumb_distance + pinky_distance) / 2
    middle_three_avg = (index_distance + middle_distance + ring_distance) / 3
    ratio = middle_three_avg / thumb_pinky_avg if thumb_pinky_avg > 0 else 0
    
    print(f"\n📊 GRUP ANALİZİ:")
    print(f"   Thumb+Pinky ortalama   : {thumb_pinky_avg:.4f}")
    print(f"   Index+Middle+Ring ort. : {middle_three_avg:.4f}")
    print(f"   Açık/Kapalı oranı      : {ratio:.4f}")
    
    return {
        'distances': all_distances,
        'thumb_pinky_avg': thumb_pinky_avg,
        'middle_three_avg': middle_three_avg,
        'ratio': ratio,
        'best_threshold': best_threshold,
        'best_score': best_score
    }

def main():
    """Ana analiz fonksiyonu"""
    print("🖖 3 PARMAK (INDEX+MIDDLE+RING) ANALİZİ")
    print("="*70)
    print("Beklenen: Başparmak ve serçe kapalı, diğer 3 parmak açık")
    print()
    
    # 3 parmak örnekleri (thumb ve pinky kapalı, index+middle+ring açık)
    three_finger_samples = [
        "0 0.49107142857142855 0.46205357142857145 0.30357142857142855 0.6919642857142857 0.43915048241615295 0.7647597789764404 2.0 0.3905041217803955 0.7001912593841553 2.0 0.38808363676071167 0.6060748100280762 2.0 0.4659406542778015 0.5488973259925842 2.0 0.5381118059158325 0.510219395160675 2.0 0.4119032323360443 0.45225244760513306 2.0 0.4354962110519409 0.3289668560028076 2.0 0.45540839433670044 0.25264298915863037 2.0 0.4687337279319763 0.1883445382118225 2.0 0.47516077756881714 0.460632860660553 2.0 0.49619776010513306 0.32862454652786255 2.0 0.5164328217506409 0.23861734569072723 2.0 0.5298705697059631 0.16292491555213928 2.0 0.5261757969856262 0.5013518929481506 2.0 0.5617967844009399 0.38780462741851807 2.0 0.5846028327941895 0.302273154258728 2.0 0.5982992053031921 0.22386781871318817 2.0 0.5713769197463989 0.5684833526611328 2.0 0.5941824913024902 0.5244352221488953 2.0 0.5770485997200012 0.5158746242523193 2.0 0.5516853928565979 0.5117459297180176 2.0 0.5168571428571429 0.5168571428571429 0.24553571428571427 0.59375 0.5155914425849915 0.7847640514373779 2.0 0.4760626554489136 0.7047127485275269 2.0 0.45358309149742126 0.6141219735145569 2.0 0.44443875551223755 0.5533768534660339 2.0 0.430707722902298 0.53121018409729 2.0 0.43449729681015015 0.5889695882797241 2.0 0.4194388687610626 0.4594899117946625 2.0 0.4114261269569397 0.383014976978302 2.0 0.40787047147750854 0.31833142042160034 2.0 0.48640012741088867 0.5801948308944702 2.0 0.47000083327293396 0.44103312492370605 2.0 0.4600716829299927 0.3547002673149109 2.0 0.45596829056739807 0.28054293990135193 2.0 0.5303767919540405 0.5841116905212402 2.0 0.5252510905265808 0.4524010121822357 2.0 0.5156847238540649 0.3629627823829651 2.0 0.5082843899726868 0.29015251994132996 2.0 0.5660385489463806 0.5959042906761169 2.0 0.5498810410499573 0.4943135976791382 2.0 0.5296419262886047 0.43391069769859314 2.0 0.5143524408340454 0.38459473848342896 2.0",
        
        "0 0.48660714285714285 0.4419642857142857 0.2857142857142857 0.7410714285714286 0.5018349885940552 0.7683414220809937 2.0 0.5662398934364319 0.7111665606498718 2.0 0.5865199565887451 0.617242157459259 2.0 0.5651496052742004 0.5333683490753174 2.0 0.5290487408638 0.4604008197784424 2.0 0.5728565454483032 0.44514715671539307 2.0 0.5804226398468018 0.31223544478416443 2.0 0.5825324058532715 0.2308855503797531 2.0 0.576573371887207 0.15733546018600464 2.0 0.5059453845024109 0.4449672996997833 2.0 0.4998249113559723 0.2952278256416321 2.0 0.49788832664489746 0.20071901381015778 2.0 0.4926759600639343 0.11803355813026428 2.0 0.4453279674053192 0.4787123203277588 2.0 0.42696425318717957 0.3511313796043396 2.0 0.42944803833961487 0.2596299648284912 2.0 0.4284455180168152 0.18322709202766418 2.0 0.3924771547317505 0.5378766059875488 2.0 0.41412344574928284 0.4651371240615845 2.0 0.4531693160533905 0.4851785898208618 2.0 0.48050692677497864 0.5200777053833008 2.0",
        
        "0 0.4419642857142857 0.48660714285714285 0.35714285714285715 0.6785714285714286 0.5370009541511536 0.7818863391876221 2.0 0.5779586434364319 0.7174980640411377 2.0 0.5574150681495667 0.6373631358146667 2.0 0.47179508209228516 0.5789967775344849 2.0 0.3965834379196167 0.5501412153244019 2.0 0.5408059358596802 0.47237688302993774 2.0 0.5488824844360352 0.34736570715904236 2.0 0.5555679798126221 0.2740994095802307 2.0 0.5522826910018921 0.21026381850242615 2.0 0.4742329716682434 0.4756973087787628 2.0 0.45224931836128235 0.34195101261138916 2.0 0.43932849168777466 0.26380008459091187 2.0 0.4216548800468445 0.19425833225250244 2.0 0.4256856143474579 0.5164204239845276 2.0 0.36871662735939026 0.40991345047950745 2.0 0.339356005191803 0.33706119656562805 2.0 0.30866095423698425 0.2692869305610657 2.0 0.3927393853664398 0.5880463123321533 2.0 0.3622964918613434 0.5175687074661255 2.0 0.3892974257469177 0.5392791032791138 2.0 0.4181411862373352 0.5710408091545105 2.0",
        
        "0 0.49107142857142855 0.5602678571428571 0.3392857142857143 0.5669642857142857 0.4893181622028351 0.8016508221626282 2.0 0.430309534072876 0.7269953489303589 2.0 0.43790745735168457 0.6341058015823364 2.0 0.48938608169555664 0.5882835388183594 2.0 0.5349952578544617 0.5693450570106506 2.0 0.43347638845443726 0.5992622375488281 2.0 0.4070412516593933 0.49168044328689575 2.0 0.38667547702789307 0.42198148369789124 2.0 0.3697505593299866 0.3648669123649597 2.0 0.49731364846229553 0.5937236547470093 2.0 0.485497385263443 0.46822893619537354 2.0 0.48251551389694214 0.3857303261756897 2.0 0.4818861782550812 0.32149481773376465 2.0 0.5568980574607849 0.6142793297767639 2.0 0.5895377993583679 0.5031518936157227 2.0 0.6062213182449341 0.42943257093429565 2.0 0.6198319792747498 0.3756175637245178 2.0 0.6060343980789185 0.6562862396240234 2.0 0.607539176940918 0.609993040561676 2.0 0.583548367023468 0.634634256362915 2.0 0.5717854499816895 0.6719356179237366 2.0",
        
        "0 0.43973214285714285 0.4419642857142857 0.53125 0.6964285714285714 0.6293094754219055 0.13847288489341736 2.0 0.5702819228172302 0.14675414562225342 2.0 0.5368661880493164 0.22456054389476776 2.0 0.5950834155082703 0.33522748947143555 2.0 0.6514756679534912 0.4331689476966858 2.0 0.3880295157432556 0.3863410949707031 2.0 0.30420127511024475 0.5071369409561157 2.0 0.25936001539230347 0.5859972834587097 2.0 0.2210340052843094 0.6638888120651245 2.0 0.4566187262535095 0.43318480253219604 2.0 0.41337883472442627 0.5768905878067017 2.0 0.39827761054039 0.6662179231643677 2.0 0.38453081250190735 0.7419355511665344 2.0 0.5341103076934814 0.43649235367774963 2.0 0.5383331775665283 0.5756208896636963 2.0 0.5407427549362183 0.666820228099823 2.0 0.5379321575164795 0.7460721731185913 2.0 0.6101816892623901 0.4088418781757355 2.0 0.6351341009140015 0.4474046528339386 2.0 0.6540115475654602 0.387345552444458 2.0 0.6641174554824829 0.32566922903060913 2.0",
        
        "0 0.42410714285714285 0.6272321428571429 0.42857142857142855 0.71875 0.548663854598999 0.941967248916626 2.0 0.596187949180603 0.8964365720748901 2.0 0.5709846019744873 0.8183883428573608 2.0 0.45174717903137207 0.7753920555114746 2.0 0.3598199486732483 0.7511917352676392 2.0 0.5851796865463257 0.6283314228057861 2.0 0.5929838418960571 0.48239269852638245 2.0 0.5925185680389404 0.39005646109580994 2.0 0.5877130031585693 0.3132689297199249 2.0 0.49676886200904846 0.6343579292297363 2.0 0.45615217089653015 0.4856037497520447 2.0 0.42448022961616516 0.3960973620414734 2.0 0.4014817476272583 0.32475829124450684 2.0 0.43620654940605164 0.6813799738883972 2.0 0.35955387353897095 0.5714986324310303 2.0 0.30411726236343384 0.49286943674087524 2.0 0.25825485587120056 0.42332202196121216 2.0 0.4012100398540497 0.75626140832901 2.0 0.36313509941101074 0.7248235940933228 2.0 0.38414090871810913 0.7604830861091614 2.0 0.40926393866539 0.7946416139602661 2.0"
    ]
    
    results = []
    
    for i, sample in enumerate(three_finger_samples):
        keypoints = parse_yolo_line(sample)
        result = analyze_finger_states(keypoints, f"ÖRNEK {i+1}")
        if result:
            results.append(result)
    
    # Genel sonuçlar
    print(f"\n" + "="*70)
    print("🏆 3 PARMAK ANALİZ SONUÇLARI")
    print("="*70)
    
    if not results:
        print("❌ Analiz yapılamadı!")
        return
    
    # İstatistikler
    all_ratios = [r['ratio'] for r in results]
    all_thumb_pinky = [r['thumb_pinky_avg'] for r in results]
    all_middle_three = [r['middle_three_avg'] for r in results]
    all_thresholds = [r['best_threshold'] for r in results if r['best_threshold']]
    
    print(f"\n📊 GENEL İSTATİSTİKLER:")
    print(f"   Açık/Kapalı oranı      : min={min(all_ratios):.3f}, max={max(all_ratios):.3f}, avg={np.mean(all_ratios):.3f}")
    print(f"   Thumb+Pinky ortalama   : min={min(all_thumb_pinky):.3f}, max={max(all_thumb_pinky):.3f}, avg={np.mean(all_thumb_pinky):.3f}")
    print(f"   Index+Middle+Ring ort. : min={min(all_middle_three):.3f}, max={max(all_middle_three):.3f}, avg={np.mean(all_middle_three):.3f}")
    
    if all_thresholds:
        print(f"   En iyi threshold'lar   : min={min(all_thresholds):.3f}, max={max(all_thresholds):.3f}, avg={np.mean(all_thresholds):.3f}")
    
    print(f"\n🎯 3 PARMAK TESPİT ÖNERİLERİ:")
    print(f"   1. Optimal threshold   : {np.mean(all_thresholds):.3f}" if all_thresholds else "   1. Threshold belirlenemedi")
    print(f"   2. Açık/Kapalı oranı   : > {min(all_ratios):.3f}")
    print(f"   3. Kapalı parmaklar    : < {max(all_thumb_pinky):.3f}")
    print(f"   4. Açık parmaklar      : > {min(all_middle_three):.3f}")

if __name__ == "__main__":
    main() 