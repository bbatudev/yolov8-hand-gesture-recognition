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
    
    return keypoints

def count_open_fingers(keypoints, threshold=0.3):
    """Count open fingers - same as in main script"""
    wrist = np.array(keypoints[0])
    tips = [np.array(keypoints[4]), np.array(keypoints[8]), np.array(keypoints[12]), np.array(keypoints[16]), np.array(keypoints[20])]
    palm_length = np.linalg.norm(np.array(keypoints[8]) - np.array(keypoints[20]))
    open_fingers = []
    for i, tip in enumerate(tips):
        distance = np.linalg.norm(tip - wrist)
        if distance > threshold * palm_length:
            open_fingers.append(i)  # 0:Thumb, 1:Index, 2:Middle, 3:Ring, 4:Pinky
    return open_fingers

def analyze_4_finger_sample(keypoints, sample_name):
    """Analyze a single 4-finger sample"""
    print(f"\n✋ {sample_name} ANALYSIS:")
    print("="*50)
    
    if len(keypoints) < 21:
        print(f"❌ Insufficient keypoints: {len(keypoints)}/21")
        return
    
    # Main points
    wrist = np.array(keypoints[0][:2])
    thumb_tip = np.array(keypoints[4][:2])
    index_tip = np.array(keypoints[8][:2])
    middle_tip = np.array(keypoints[12][:2])
    ring_tip = np.array(keypoints[16][:2])
    pinky_tip = np.array(keypoints[20][:2])
    
    # Calculate key distances
    thumb_distance = np.linalg.norm(thumb_tip - wrist)
    index_distance = np.linalg.norm(index_tip - wrist)
    middle_distance = np.linalg.norm(middle_tip - wrist)
    ring_distance = np.linalg.norm(ring_tip - wrist)
    pinky_distance = np.linalg.norm(pinky_tip - wrist)
    
    other_fingers = [index_distance, middle_distance, ring_distance, pinky_distance]
    others_avg = np.mean(other_fingers)
    others_min = min(other_fingers)
    others_max = max(other_fingers)
    
    all_distances = [thumb_distance, index_distance, middle_distance, ring_distance, pinky_distance]
    max_distance = max(all_distances)
    avg_distance = np.mean(all_distances)
    
    # Y coordinate analysis
    thumb_y_diff = thumb_tip[1] - wrist[1]
    
    # Open finger count
    open_fingers = count_open_fingers(keypoints, threshold=0.3)
    open_fingers_no_thumb = [f for f in open_fingers if f != 0]
    total_open = len(open_fingers)
    others_open = len(open_fingers_no_thumb)
    
    print(f"📏 Individual Distances:")
    print(f"   Thumb    : {thumb_distance:.4f}")
    print(f"   Index    : {index_distance:.4f}")
    print(f"   Middle   : {middle_distance:.4f}")
    print(f"   Ring     : {ring_distance:.4f}")
    print(f"   Pinky    : {pinky_distance:.4f}")
    
    print(f"\n📊 Key Statistics:")
    print(f"   Max distance       : {max_distance:.4f}")
    print(f"   Avg distance       : {avg_distance:.4f}")
    print(f"   Thumb Y-diff       : {thumb_y_diff:.4f}")
    print(f"   Others avg         : {others_avg:.4f}")
    
    print(f"\n🔢 Finger Count Analysis:")
    print(f"   Open fingers       : {open_fingers}")
    print(f"   Total open         : {total_open}/5")
    print(f"   Others open        : {others_open}/4")
    print(f"   Thumb in open list : {0 in open_fingers}")
    
    print(f"\n🧪 Current Algorithm Tests:")
    
    # Fist test
    fist_test = max_distance < 0.35 and avg_distance < 0.25
    print(f"   Fist test (max<0.35, avg<0.25): {'✅ FIST' if fist_test else '❌ NOT FIST'}")
    
    # Thumb gesture test
    thumb_gesture_test = thumb_distance > 0.3 and others_open <= 1
    print(f"   Thumb gesture test (thumb>0.3, others<=1): {'✅ THUMB GESTURE' if thumb_gesture_test else '❌ NOT THUMB GESTURE'}")
    
    # Multi-finger test
    multi_finger_test = total_open >= 4
    print(f"   Multi-finger test (total>=4): {'✅ MULTI-FINGER' if multi_finger_test else '❌ NOT MULTI-FINGER'}")
    
    # 4 finger test
    four_finger_test = total_open == 4
    print(f"   4 finger test (total==4): {'✅ FOUR FINGERS' if four_finger_test else '❌ NOT FOUR FINGERS'}")
    
    # 5 finger test (should be false)
    five_finger_test = total_open == 5
    print(f"   5 finger test (total==5): {'✅ FIVE FINGERS' if five_finger_test else '❌ NOT FIVE FINGERS'}")
    
    return {
        'thumb_distance': thumb_distance,
        'others_avg': others_avg,
        'max_distance': max_distance,
        'avg_distance': avg_distance,
        'thumb_y_diff': thumb_y_diff,
        'total_open': total_open,
        'others_open': others_open,
        'open_fingers': open_fingers,
        'thumb_in_open': 0 in open_fingers
    }

def main():
    """Main analysis function"""
    print("✋ 4 FINGERS OPEN GESTURE ANALYSIS")
    print("="*60)
    
    # All 8 four-finger samples
    four_finger_samples = [
        "0 0.5267857142857143 0.5424107142857143 0.42857142857142855 0.6830357142857143 0.45157039165496826 0.8421063423156738 2.0 0.36067548394203186 0.733379065990448 2.0 0.37214258313179016 0.6238514184951782 2.0 0.42217934131622314 0.560577392578125 2.0 0.46660327911376953 0.532593309879303 2.0 0.39138686656951904 0.571943461894989 2.0 0.3683977425098419 0.43300989270210266 2.0 0.35892394185066223 0.34686776995658875 2.0 0.36096256971359253 0.2831936776638031 2.0 0.4731663465499878 0.580169141292572 2.0 0.4818623661994934 0.42446714639663696 2.0 0.49042659997940063 0.32527127861976624 2.0 0.5024362802505493 0.24767401814460754 2.0 0.5401672124862671 0.6127166152000427 2.0 0.5742683410644531 0.47347721457481384 2.0 0.5971888303756714 0.38653793931007385 2.0 0.6179815530776978 0.31917861104011536 2.0 0.5892287492752075 0.6602886319160461 2.0 0.6403735876083374 0.5717918276786804 2.0 0.6716868281364441 0.5157904624938965 2.0 0.69795823097229 0.4650404155254364 2.0",
        
        "0 0.46651785714285715 0.5647321428571429 0.3169642857142857 0.5848214285714286 0.43697935342788696 0.8156496286392212 2.0 0.37432339787483215 0.7608985900878906 2.0 0.35451626777648926 0.6789849400520325 2.0 0.4188692271709442 0.623348593711853 2.0 0.4843708574771881 0.6086732745170593 2.0 0.38364940881729126 0.5562488436698914 2.0 0.37773874402046204 0.45427602529525757 2.0 0.37729114294052124 0.3902391791343689 2.0 0.3771284222602844 0.3353584110736847 2.0 0.4475470185279846 0.5512194037437439 2.0 0.4577357769012451 0.44445696473121643 2.0 0.4625121057033539 0.37732553482055664 2.0 0.4626733362674713 0.3209091126918793 2.0 0.499299019575119 0.5708615183830261 2.0 0.5257792472839355 0.47830232977867126 2.0 0.5370269417762756 0.4221338629722595 2.0 0.5413987040519714 0.37155231833457947 2.0 0.5430538654327393 0.6091294884681702 2.0 0.5666893124580383 0.5427935719490051 2.0 0.5765406489372253 0.4982658624649048 2.0 0.582362949848175 0.45832252502441406 2.0",
        
        "0 0.45535714285714285 0.5022321428571429 0.375 0.6473214285714286 0.5425183773040771 0.7817256450653076 2.0 0.5979470610618591 0.7000561356544495 2.0 0.5999970436096191 0.5908651351928711 2.0 0.5086759328842163 0.520911455154419 2.0 0.4342261552810669 0.49065515398979187 2.0 0.5792458653450012 0.48374220728874207 2.0 0.5806542634963989 0.3673087954521179 2.0 0.5717236399650574 0.29722076654434204 2.0 0.5592156648635864 0.23660732805728912 2.0 0.5052953362464905 0.48580384254455566 2.0 0.4822542369365692 0.3615809977054596 2.0 0.464186429977417 0.2869566082954407 2.0 0.44661998748779297 0.22415870428085327 2.0 0.44701921939849854 0.5129345059394836 2.0 0.40523889660835266 0.40321558713912964 2.0 0.38789987564086914 0.3354846239089966 2.0 0.3718627691268921 0.2788802683353424 2.0 0.39444732666015625 0.5638208985328674 2.0 0.3518596291542053 0.48233258724212646 2.0 0.3317360281944275 0.4280638098716736 2.0 0.31564050912857056 0.3764772117137909 2.0",
        
        "0 0.5424107142857143 0.5111607142857143 0.46875 0.84375 0.5062680840492249 0.891065776348114 2.0 0.6301501393318176 0.8301041126251221 2.0 0.6866090297698975 0.700824499130249 2.0 0.5327382683753967 0.6172271966934204 2.0 0.3983853757381439 0.5950788259506226 2.0 0.6901519298553467 0.4951893091201782 2.0 0.7273156046867371 0.34287163615226746 2.0 0.7327616214752197 0.24364574253559113 2.0 0.7284882068634033 0.17335128784179688 2.0 0.5749343633651733 0.46638381481170654 2.0 0.6120689511299133 0.30557870864868164 2.0 0.6293445229530334 0.20434707403182983 2.0 0.6425199508666992 0.13513469696044922 2.0 0.46709883213043213 0.48405811190605164 2.0 0.49326199293136597 0.329911470413208 2.0 0.521335244178772 0.2379150539636612 2.0 0.5465741157531738 0.16884911060333252 2.0 0.3534964919090271 0.5376467108726501 2.0 0.35836362838745117 0.4218311309814453 2.0 0.3681817054748535 0.3478582501411438 2.0 0.3826175034046173 0.2830723524093628 2.0",
        
        "0 0.48214285714285715 0.5669642857142857 0.3482142857142857 0.6785714285714286 0.39542055130004883 0.8638925552368164 2.0 0.35370370745658875 0.8597691059112549 2.0 0.36064019799232483 0.8307304382324219 2.0 0.4480048716068268 0.801302433013916 2.0 0.5299700498580933 0.7756439447402954 2.0 0.3599158525466919 0.6380268335342407 2.0 0.36465150117874146 0.5029566884040833 2.0 0.37263283133506775 0.41471901535987854 2.0 0.3803342580795288 0.3332502841949463 2.0 0.4374430179595947 0.6167871952056885 2.0 0.4621368944644928 0.46621760725975037 2.0 0.4808287024497986 0.36925169825553894 2.0 0.49197694659233093 0.27454063296318054 2.0 0.5027785301208496 0.629676103591919 2.0 0.5292485356330872 0.4976685345172882 2.0 0.5486526489257812 0.41568854451179504 2.0 0.5596791505813599 0.3326326906681061 2.0 0.5565534830093384 0.6636388301849365 2.0 0.5836361050605774 0.571138858795166 2.0 0.6004646420478821 0.5091773867607117 2.0 0.6117678880691528 0.4496278464794159 2.0",
        
        "0 0.44419642857142855 0.5022321428571429 0.40625 0.5848214285714286 0.5720058083534241 0.7518402934074402 2.0 0.6054508090019226 0.7060369849205017 2.0 0.5790524482727051 0.6551072001457214 2.0 0.4865974187850952 0.6383305788040161 2.0 0.41899019479751587 0.6245458126068115 2.0 0.5563092231750488 0.510586678981781 2.0 0.5446933507919312 0.3939112424850464 2.0 0.5291029214859009 0.31852033734321594 2.0 0.5100487470626831 0.25638705492019653 2.0 0.48956793546676636 0.5241908431053162 2.0 0.4424564242362976 0.4082820415496826 2.0 0.4124205410480499 0.33549952507019043 2.0 0.3830145597457886 0.26965534687042236 2.0 0.44364461302757263 0.5606351494789124 2.0 0.3748772442340851 0.46973687410354614 2.0 0.33069849014282227 0.4063658118247986 2.0 0.2894473671913147 0.34571439027786255 2.0 0.41455915570259094 0.6153111457824707 2.0 0.3538705110549927 0.5470899939537048 2.0 0.3195628821849823 0.5037035346031189 2.0 0.2893134355545044 0.4566011428833008 2.0",
        
        "0 0.421875 0.4017857142857143 0.3169642857142857 0.5089285714285714 0.4834401309490204 0.6155329346656799 2.0 0.524689257144928 0.5546659231185913 2.0 0.5387780070304871 0.4843071401119232 2.0 0.4977073073387146 0.43366700410842896 2.0 0.46170780062675476 0.3997464179992676 2.0 0.4836488366127014 0.38233682513237 2.0 0.46345382928848267 0.3009827733039856 2.0 0.44610852003097534 0.2524709105491638 2.0 0.42916175723075867 0.2101733684539795 2.0 0.43523743748664856 0.3900524079799652 2.0 0.4070279002189636 0.29628196358680725 2.0 0.3876103162765503 0.24101191759109497 2.0 0.37168174982070923 0.19379934668540955 2.0 0.39720216393470764 0.41651031374931335 2.0 0.3625161051750183 0.33615538477897644 2.0 0.3422265350818634 0.2846270203590393 2.0 0.3263956904411316 0.23826202750205994 2.0 0.3656318783760071 0.459481805562973 2.0 0.3384353518486023 0.4024530351161957 2.0 0.32270941138267517 0.3668166399002075 2.0 0.30955368280410767 0.3317531645298004 2.0",
        
        "0 0.515625 0.453125 0.38839285714285715 0.5669642857142857 0.40800172090530396 0.6808305382728577 2.0 0.5232443809509277 0.6935896873474121 2.0 0.6074224710464478 0.6564363837242126 2.0 0.6677181720733643 0.6139135360717773 2.0 0.6641566157341003 0.589703381061554 2.0 0.5724666714668274 0.5171827673912048 2.0 0.5988661050796509 0.40018513798713684 2.0 0.6086348295211792 0.3242393732070923 2.0 0.612304151058197 0.2664417624473572 2.0 0.5071205496788025 0.49390092492103577 2.0 0.5258521437644958 0.3650023341178894 2.0 0.5383220314979553 0.2803195118904114 2.0 0.5453950762748718 0.21567723155021667 2.0 0.44647395610809326 0.4945255517959595 2.0 0.45973578095436096 0.3819820284843445 2.0 0.46265682578086853 0.3079057037830353 2.0 0.46401503682136536 0.24749372899532318 2.0 0.3964993357658386 0.5150163769721985 2.0 0.3840923309326172 0.4411746859550476 2.0 0.3738963007926941 0.38699883222579956 2.0 0.3674299120903015 0.34170204401016235 2.0"
    ]
    
    results = []
    
    for i, sample in enumerate(four_finger_samples):
        keypoints = parse_yolo_line(sample)
        result = analyze_4_finger_sample(keypoints, f"4 FINGERS SAMPLE {i+1}")
        if result:
            results.append(result)
    
    # Overall results
    print("\n" + "="*60)
    print("🏆 4 FINGERS ANALYSIS RESULTS")
    print("="*60)
    
    if not results:
        print("❌ No successful analysis!")
        return
    
    # Collect statistics
    all_total_open = [r['total_open'] for r in results]
    all_others_open = [r['others_open'] for r in results]
    all_max_distances = [r['max_distance'] for r in results]
    all_avg_distances = [r['avg_distance'] for r in results]
    all_thumb_in_open = [r['thumb_in_open'] for r in results]
    
    print(f"\n📈 All Sample Comparison:")
    for i, result in enumerate(results):
        print(f"   Sample {i+1}: Total={result['total_open']}/5, Others={result['others_open']}/4, "
              f"Thumb_in_list={result['thumb_in_open']}, Max={result['max_distance']:.3f}")
    
    print(f"\n📊 CRITICAL STATISTICS:")
    print(f"   Total open fingers : min={min(all_total_open)}, max={max(all_total_open)}, avg={np.mean(all_total_open):.1f}")
    print(f"   Others open        : min={min(all_others_open)}, max={max(all_others_open)}, avg={np.mean(all_others_open):.1f}")
    print(f"   Max distances      : min={min(all_max_distances):.3f}, max={max(all_max_distances):.3f}, avg={np.mean(all_max_distances):.3f}")
    print(f"   Avg distances      : min={min(all_avg_distances):.3f}, max={max(all_avg_distances):.3f}, avg={np.mean(all_avg_distances):.3f}")
    print(f"   Thumb in open list : {sum(all_thumb_in_open)}/{len(all_thumb_in_open)} samples")
    
    print(f"\n🎯 ALGORITHM COMPATIBILITY:")
    fist_conflicts = sum(1 for r in results if r['max_distance'] < 0.35 and r['avg_distance'] < 0.25)
    thumb_gesture_conflicts = sum(1 for r in results if r['others_open'] <= 1)
    four_finger_correct = sum(1 for r in results if r['total_open'] == 4)
    
    print(f"   Samples conflicting with FIST: {fist_conflicts}/{len(results)}")
    print(f"   Samples conflicting with THUMB GESTURE: {thumb_gesture_conflicts}/{len(results)}")
    print(f"   Samples correctly detected as 4 fingers: {four_finger_correct}/{len(results)}")
    
    if four_finger_correct != len(results):
        print(f"   ⚠️  WARNING: {len(results) - four_finger_correct} samples NOT detected as 4 fingers!")
        wrong_samples = [i+1 for i, r in enumerate(results) if r['total_open'] != 4]
        print(f"   🔍 Wrong samples: {wrong_samples}")

if __name__ == "__main__":
    main() 