import numpy as np

def parse_yolo_line(line):
    """Parse YOLO format line"""
    parts = line.strip().split()
    keypoints = []
    for i in range(5, min(len(parts), 5 + 21*3), 3):
        if i+2 < len(parts):
            x = float(parts[i])
            y = float(parts[i+1])
            v = float(parts[i+2])
            keypoints.append([x, y, v])
    return np.array(keypoints)

def analyze_finger_pattern(keypoints):
    """Parmak desenini analiz et"""
    if len(keypoints) < 21:
        return None
    
    wrist = keypoints[0][:2]
    thumb_tip = keypoints[4][:2]
    index_tip = keypoints[8][:2]
    middle_tip = keypoints[12][:2]
    ring_tip = keypoints[16][:2]
    pinky_tip = keypoints[20][:2]
    
    # Mesafe hesaplamaları
    distances = [
        np.linalg.norm(thumb_tip - wrist),    # 0: Thumb
        np.linalg.norm(index_tip - wrist),    # 1: Index
        np.linalg.norm(middle_tip - wrist),   # 2: Middle
        np.linalg.norm(ring_tip - wrist),     # 3: Ring
        np.linalg.norm(pinky_tip - wrist)     # 4: Pinky
    ]
    
    return distances

def main():
    """3, 4, 5 parmak karşılaştırması"""
    print("🆚 3-4-5 PARMAK KARŞILAŞTIRMA ANALİZİ")
    print("="*80)
    
    # 3 PARMAK: Thumb+Pinky kapalı, Index+Middle+Ring açık
    samples_3 = [
        "0 0.49107142857142855 0.46205357142857145 0.30357142857142855 0.6919642857142857 0.43915048241615295 0.7647597789764404 2.0 0.3905041217803955 0.7001912593841553 2.0 0.38808363676071167 0.6060748100280762 2.0 0.4659406542778015 0.5488973259925842 2.0 0.5381118059158325 0.510219395160675 2.0 0.4119032323360443 0.45225244760513306 2.0 0.4354962110519409 0.3289668560028076 2.0 0.45540839433670044 0.25264298915863037 2.0 0.4687337279319763 0.1883445382118225 2.0 0.47516077756881714 0.460632860660553 2.0 0.49619776010513306 0.32862454652786255 2.0 0.5164328217506409 0.23861734569072723 2.0 0.5298705697059631 0.16292491555213928 2.0 0.5261757969856262 0.5013518929481506 2.0 0.5617967844009399 0.38780462741851807 2.0 0.5846028327941895 0.302273154258728 2.0 0.5982992053031921 0.22386781871318817 2.0 0.5713769197463989 0.5684833526611328 2.0 0.5941824913024902 0.5244352221488953 2.0 0.5770485997200012 0.5158746242523193 2.0 0.5516853928565979 0.5117459297180176 2.0 0.5516853928565979 0.5117459297180176 2.0",
        "0 0.40848214285714285 0.37723214285714285 0.3080357142857143 0.4955357142857143 0.4914824366569519 0.5828766822814941 2.0 0.5188562273979187 0.5224488377571106 2.0 0.5089384317398071 0.45918363332748413 2.0 0.4729297161102295 0.4132454991340637 2.0 0.43955129384994507 0.374174028635025 2.0 0.4717763662338257 0.35772740840911865 2.0 0.4466383457183838 0.27354833483695984 2.0 0.4314320683479309 0.22531260550022125 2.0 0.4149673283100128 0.18267233669757843 2.0 0.4298791289329529 0.3712265193462372 2.0 0.39926770329475403 0.2778976559638977 2.0 0.3816802203655243 0.2231231927871704 2.0 0.3653552830219269 0.17610584199428558 2.0 0.3974190354347229 0.40467366576194763 2.0 0.35143303871154785 0.33143720030784607 2.0 0.3253483176231384 0.2777417004108429 2.0 0.30130884051322937 0.23323510587215424 2.0 0.3748074769973755 0.4518231153488159 2.0 0.37182649970054626 0.4125770628452301 2.0 0.3990134298801422 0.4231615960597992 2.0 0.42190319299697876 0.4422098398208618 2.0"
    ]
    
    # 4 PARMAK: Thumb kapalı, Index+Middle+Ring+Pinky açık  
    samples_4 = [
        "0 0.5267857142857143 0.5424107142857143 0.42857142857142855 0.6830357142857143 0.45157039165496826 0.8421063423156738 2.0 0.36067548394203186 0.733379065990448 2.0 0.37214258313179016 0.6238514184951782 2.0 0.42217934131622314 0.560577392578125 2.0 0.46660327911376953 0.532593309879303 2.0 0.39138686656951904 0.571943461894989 2.0 0.3683977425098419 0.43300989270210266 2.0 0.35892394185066223 0.34686776995658875 2.0 0.36096256971359253 0.2831936776638031 2.0 0.4731663465499878 0.580169141292572 2.0 0.4818623661994934 0.42446714639663696 2.0 0.49042659997940063 0.32527127861976624 2.0 0.5024362802505493 0.24767401814460754 2.0 0.5401672124862671 0.6127166152000427 2.0 0.5742683410644531 0.47347721457481384 2.0 0.5971888303756714 0.38653793931007385 2.0 0.6179815530776978 0.31917861104011536 2.0 0.5892287492752075 0.6602886319160461 2.0 0.6403735876083374 0.5717918276786804 2.0 0.6716868281364441 0.5157904624938965 2.0 0.69795823097229 0.4650404155254364 2.0",
        "0 0.46651785714285715 0.5647321428571429 0.3169642857142857 0.5848214285714286 0.43697935342788696 0.8156496286392212 2.0 0.37432339787483215 0.7608985900878906 2.0 0.35451626777648926 0.6789849400520325 2.0 0.4188692271709442 0.623348593711853 2.0 0.4843708574771881 0.6086732745170593 2.0 0.38364940881729126 0.5562488436698914 2.0 0.37773874402046204 0.45427602529525757 2.0 0.37729114294052124 0.3902391791343689 2.0 0.3771284222602844 0.3353584110736847 2.0 0.4475470185279846 0.5512194037437439 2.0 0.4577357769012451 0.44445696473121643 2.0 0.4625121057033539 0.37732553482055664 2.0 0.4626733362674713 0.3209091126918793 2.0 0.499299019575119 0.5708615183830261 2.0 0.5257792472839355 0.47830232977867126 2.0 0.5370269417762756 0.4221338629722595 2.0 0.5413987040519714 0.37155231833457947 2.0 0.5430538654327393 0.6091294884681702 2.0 0.5666893124580383 0.5427935719490051 2.0 0.5765406489372253 0.4982658624649048 2.0 0.582362949848175 0.45832252502441406 2.0"
    ]
    
    # 5 PARMAK: Tüm parmaklar açık
    samples_5 = [
        "0 0.46651785714285715 0.49107142857142855 0.3169642857142857 0.5357142857142857 0.48309236764907837 0.7163426876068115 2.0 0.4174393117427826 0.6634458303451538 2.0 0.38377609848976135 0.5823003053665161 2.0 0.37617403268814087 0.5101341605186462 2.0 0.3530091941356659 0.4554878771305084 2.0 0.438473105430603 0.4833811819553375 2.0 0.44120508432388306 0.3922432065010071 2.0 0.4463641047477722 0.3399854302406311 2.0 0.4518919587135315 0.294249951839447 2.0 0.4861244261264801 0.4816085696220398 2.0 0.4931791126728058 0.3834184408187866 2.0 0.4972662925720215 0.32293981313705444 2.0 0.49901512265205383 0.2714407742023468 2.0 0.5287731289863586 0.49805980920791626 2.0 0.5356495976448059 0.40958815813064575 2.0 0.5379229784011841 0.3564436137676239 2.0 0.5372802019119263 0.31134337186813354 2.0 0.5707579255104065 0.5304220914840698 2.0 0.5823127627372742 0.46903520822525024 2.0 0.584537148475647 0.429551362991333 2.0 0.5842128396034241 0.3944624662399292 2.0"
    ]
    
    # Analiz
    results_3 = []
    results_4 = []
    results_5 = []
    
    print("📊 VERİ ANALİZİ:")
    print("="*50)
    
    # 3 parmak analizi
    print("\n🖖 3 PARMAK (Thumb+Pinky kapalı):")
    for i, sample in enumerate(samples_3):
        keypoints = parse_yolo_line(sample)
        distances = analyze_finger_pattern(keypoints)
        if distances:
            results_3.append(distances)
            print(f"   Örnek {i+1}: T={distances[0]:.3f}, I={distances[1]:.3f}, M={distances[2]:.3f}, R={distances[3]:.3f}, P={distances[4]:.3f}")
    
    # 4 parmak analizi
    print("\n🤟 4 PARMAK (Thumb kapalı):")
    for i, sample in enumerate(samples_4):
        keypoints = parse_yolo_line(sample)
        distances = analyze_finger_pattern(keypoints)
        if distances:
            results_4.append(distances)
            print(f"   Örnek {i+1}: T={distances[0]:.3f}, I={distances[1]:.3f}, M={distances[2]:.3f}, R={distances[3]:.3f}, P={distances[4]:.3f}")
    
    # 5 parmak analizi
    print("\n🖐️ 5 PARMAK (Tümü açık):")
    for i, sample in enumerate(samples_5[:1]):  # Sadece 1 örnek
        keypoints = parse_yolo_line(sample)
        distances = analyze_finger_pattern(keypoints)
        if distances:
            results_5.append(distances)
            print(f"   Örnek {i+1}: T={distances[0]:.3f}, I={distances[1]:.3f}, M={distances[2]:.3f}, R={distances[3]:.3f}, P={distances[4]:.3f}")
    
    # İstatistiksel karşılaştırma
    print(f"\n" + "="*80)
    print("📈 İSTATİSTİKSEL KARŞILAŞTIRMA")
    print("="*80)
    
    finger_names = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
    
    for finger_idx, finger_name in enumerate(finger_names):
        print(f"\n{finger_name} Mesafeleri:")
        
        if results_3:
            finger_3 = [r[finger_idx] for r in results_3]
            print(f"   3 parmak: min={min(finger_3):.3f}, max={max(finger_3):.3f}, avg={np.mean(finger_3):.3f}")
        
        if results_4:
            finger_4 = [r[finger_idx] for r in results_4]
            print(f"   4 parmak: min={min(finger_4):.3f}, max={max(finger_4):.3f}, avg={np.mean(finger_4):.3f}")
        
        if results_5:
            finger_5 = [r[finger_idx] for r in results_5]
            print(f"   5 parmak: min={min(finger_5):.3f}, max={max(finger_5):.3f}, avg={np.mean(finger_5):.3f}")
    
    # AYIRICI KRİTERLER
    print(f"\n" + "="*80)
    print("🎯 AYIRICI KRİTERLER VE ÖNERİLER")
    print("="*80)
    
    if results_3 and results_4 and results_5:
        # Thumb analizi
        thumb_3 = np.mean([r[0] for r in results_3])
        thumb_4 = np.mean([r[0] for r in results_4])
        thumb_5 = np.mean([r[0] for r in results_5])
        
        # Pinky analizi
        pinky_3 = np.mean([r[4] for r in results_3])
        pinky_4 = np.mean([r[4] for r in results_4])
        pinky_5 = np.mean([r[4] for r in results_5])
        
        # Index+Middle+Ring analizi
        middle_3_avg = np.mean([(r[1]+r[2]+r[3])/3 for r in results_3])
        middle_4_avg = np.mean([(r[1]+r[2]+r[3])/3 for r in results_4])
        middle_5_avg = np.mean([(r[1]+r[2]+r[3])/3 for r in results_5])
        
        print(f"📊 ORTALAMA DEĞERLERİ:")
        print(f"   Thumb    : 3P={thumb_3:.3f}, 4P={thumb_4:.3f}, 5P={thumb_5:.3f}")
        print(f"   Pinky    : 3P={pinky_3:.3f}, 4P={pinky_4:.3f}, 5P={pinky_5:.3f}")
        print(f"   I+M+R ort: 3P={middle_3_avg:.3f}, 4P={middle_4_avg:.3f}, 5P={middle_5_avg:.3f}")
        
        print(f"\n🎯 OPTIMAL THRESHOLD ÖNERİLERİ:")
        print(f"   3 parmak için:")
        print(f"   - Thumb < {max([r[0] for r in results_3]):.3f} VE Pinky < {max([r[4] for r in results_3]):.3f}")
        print(f"   - Index+Middle+Ring > {min([(r[1]+r[2]+r[3])/3 for r in results_3]):.3f}")
        
        print(f"\n   4 parmak için:")
        print(f"   - Thumb < {max([r[0] for r in results_4]):.3f}")
        print(f"   - Index+Middle+Ring+Pinky > {min([(r[1]+r[2]+r[3]+r[4])/4 for r in results_4]):.3f}")
        
        print(f"\n   5 parmak için:")
        print(f"   - Tüm parmaklar > {min([min(r) for r in results_5]):.3f}")
        
        # SMART THRESHOLDS
        print(f"\n🧠 AKILLI THRESHOLD SİSTEMİ:")
        safe_thumb_3_4 = (max([r[0] for r in results_3]) + max([r[0] for r in results_4])) / 2
        safe_pinky_3 = max([r[4] for r in results_3])
        safe_others_min = min([min(r[1:4]) for r in results_3 + results_4])
        
        print(f"   Thumb threshold (3-4 ayırıcı): {safe_thumb_3_4:.3f}")
        print(f"   Pinky threshold (3P kapalı)   : {safe_pinky_3:.3f}")
        print(f"   Others threshold (açık)      : {safe_others_min:.3f}")

if __name__ == "__main__":
    main() 