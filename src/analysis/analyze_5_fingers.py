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

def analyze_5_finger_sample(keypoints, sample_name):
    """Analyze a single 5-finger sample"""
    print(f"\n🖐️ {sample_name} ANALYSIS:")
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
    
    # 5 finger test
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
    print("🖐️ 5 FINGERS OPEN GESTURE ANALYSIS")
    print("="*60)
    
    # All 7 five-finger samples
    five_finger_samples = [
        "0 0.46651785714285715 0.49107142857142855 0.3169642857142857 0.5357142857142857 0.48309236764907837 0.7163426876068115 2.0 0.4174393117427826 0.6634458303451538 2.0 0.38377609848976135 0.5823003053665161 2.0 0.37617403268814087 0.5101341605186462 2.0 0.3530091941356659 0.4554878771305084 2.0 0.438473105430603 0.4833811819553375 2.0 0.44120508432388306 0.3922432065010071 2.0 0.4463641047477722 0.3399854302406311 2.0 0.4518919587135315 0.294249951839447 2.0 0.4861244261264801 0.4816085696220398 2.0 0.4931791126728058 0.3834184408187866 2.0 0.4972662925720215 0.32293981313705444 2.0 0.49901512265205383 0.2714407742023468 2.0 0.5287731289863586 0.49805980920791626 2.0 0.5356495976448059 0.40958815813064575 2.0 0.5379229784011841 0.3564436137676239 2.0 0.5372802019119263 0.31134337186813354 2.0 0.5707579255104065 0.5304220914840698 2.0 0.5823127627372742 0.46903520822525024 2.0 0.584537148475647 0.429551362991333 2.0 0.5842128396034241 0.3944624662399292 2.0 0.5842128396034241 0.3944624662399292 2.0",
        
        "0 0.41964285714285715 0.4955357142857143 0.5178571428571429 0.7767857142857143 0.5069624781608582 0.8416909575462341 2.0 0.3864991366863251 0.7698401212692261 2.0 0.3087564706802368 0.6529006958007812 2.0 0.2627814710140228 0.560149073600769 2.0 0.20925280451774597 0.5025090575218201 2.0 0.4153752326965332 0.4752235412597656 2.0 0.4354014992713928 0.34159594774246216 2.0 0.458629846572876 0.2614589035511017 2.0 0.48041829466819763 0.1934642195701599 2.0 0.48963063955307007 0.4707050919532776 2.0 0.5078451633453369 0.32038769125938416 2.0 0.5262711048126221 0.22825953364372253 2.0 0.5406996607780457 0.15441003441810608 2.0 0.5547325611114502 0.49639683961868286 2.0 0.5650025606155396 0.3614281415939331 2.0 0.5717533826828003 0.27494552731513977 2.0 0.5734779238700867 0.20210915803909302 2.0 0.6215957403182983 0.5491724610328674 2.0 0.6378991603851318 0.46773868799209595 2.0 0.6304584741592407 0.4219868779182434 2.0 0.6151182651519775 0.38146519660949707 2.0",
        
        "0 0.3950892857142857 0.4263392857142857 0.42410714285714285 0.6473214285714286 0.42643746733665466 0.7066976428031921 2.0 0.30495786666870117 0.6408858895301819 2.0 0.2676563858985901 0.5391818881034851 2.0 0.264417439699173 0.4450967311859131 2.0 0.23139329254627228 0.3928537666797638 2.0 0.3391699492931366 0.4434301257133484 2.0 0.35674387216567993 0.31819087266921997 2.0 0.3759633004665375 0.24511703848838806 2.0 0.3954392671585083 0.1886448711156845 2.0 0.41593247652053833 0.4432174563407898 2.0 0.4338974952697754 0.30402886867523193 2.0 0.44861361384391785 0.21709969639778137 2.0 0.46506425738334656 0.1499006152153015 2.0 0.48002567887306213 0.4630255401134491 2.0 0.4925491511821747 0.33337491750717163 2.0 0.5039316415786743 0.25407490134239197 2.0 0.5153385400772095 0.19372114539146423 2.0 0.5328966379165649 0.49473685026168823 2.0 0.5481537580490112 0.40324148535728455 2.0 0.5573080778121948 0.3466372489929199 2.0 0.5647557973861694 0.29887449741363525 2.0",
        
        "0 0.45535714285714285 0.5401785714285714 0.6964285714285714 0.7053571428571429 0.43965065479278564 0.8482987880706787 2.0 0.34009116888046265 0.7928721904754639 2.0 0.26793062686920166 0.7026107907295227 2.0 0.21639488637447357 0.6170387864112854 2.0 0.15584418177604675 0.5549691915512085 2.0 0.4001486599445343 0.5444663166999817 2.0 0.39520227909088135 0.41429468989372253 2.0 0.395797997713089 0.33264368772506714 2.0 0.40249747037887573 0.2589271664619446 2.0 0.4803867042064667 0.5422235727310181 2.0 0.5150783061981201 0.4019642472267151 2.0 0.5433849692344666 0.3142756223678589 2.0 0.5698411464691162 0.2349444031715393 2.0 0.5470971465110779 0.5694699883460999 2.0 0.5901203155517578 0.44392871856689453 2.0 0.620053231716156 0.3627084791660309 2.0 0.6462547183036804 0.28802528977394104 2.0 0.6051065325737 0.6196988224983215 2.0 0.6721709966659546 0.5407481789588928 2.0 0.7202293872833252 0.49182143807411194 2.0 0.7628044486045837 0.4422847330570221 2.0",
        
        "0 0.5 0.546875 0.7053571428571429 0.7008928571428571 0.47690004110336304 0.8568167686462402 2.0 0.3757573962211609 0.7997734546661377 2.0 0.30605435371398926 0.7089821696281433 2.0 0.2536262273788452 0.6232022643089294 2.0 0.19219699501991272 0.5626693964004517 2.0 0.44160813093185425 0.5573650598526001 2.0 0.43513068556785583 0.42818084359169006 2.0 0.4346078634262085 0.3470499515533447 2.0 0.4402350187301636 0.2733153700828552 2.0 0.5213710069656372 0.5548526048660278 2.0 0.5564601421356201 0.4144935607910156 2.0 0.58452308177948 0.3243563175201416 2.0 0.6118592023849487 0.24274829030036926 2.0 0.5881057977676392 0.5822266340255737 2.0 0.6332142949104309 0.45731890201568604 2.0 0.6637513637542725 0.37594467401504517 2.0 0.6915583610534668 0.30198508501052856 2.0 0.6455949544906616 0.6328530311584473 2.0 0.71369469165802 0.5549569129943848 2.0 0.7633520364761353 0.5065025687217712 2.0 0.8086273670196533 0.45859092473983765 2.0",
        
        "0 0.45089285714285715 0.5245535714285714 0.5 0.5491071428571429 0.4781157374382019 0.7550874948501587 2.0 0.3973696827888489 0.7042725682258606 2.0 0.33885687589645386 0.6300417184829712 2.0 0.29551762342453003 0.5587438344955444 2.0 0.2475762516260147 0.5071763396263123 2.0 0.4388768672943115 0.5078335404396057 2.0 0.42942309379577637 0.4128004312515259 2.0 0.4267275333404541 0.3555554449558258 2.0 0.42709702253341675 0.30451977252960205 2.0 0.49774590134620667 0.5080860257148743 2.0 0.5144203305244446 0.4067996144294739 2.0 0.5240198373794556 0.34789222478866577 2.0 0.5318326950073242 0.2947289049625397 2.0 0.5469167828559875 0.5294793844223022 2.0 0.5727537274360657 0.44334957003593445 2.0 0.5857114791870117 0.39073070883750916 2.0 0.593621015548706 0.342624306678772 2.0 0.5895244479179382 0.5677565932273865 2.0 0.6228205561637878 0.5124574899673462 2.0 0.6421805620193481 0.47651827335357666 2.0 0.6594739556312561 0.441396564245224 2.0",
        
        "0 0.5245535714285714 0.5245535714285714 0.39732142857142855 0.5044642857142857 0.3723594844341278 0.7101730704307556 2.0 0.47842156887054443 0.7350744009017944 2.0 0.5681370496749878 0.7039842009544373 2.0 0.6282030940055847 0.6555638313293457 2.0 0.6809276342391968 0.6362777948379517 2.0 0.5425318479537964 0.5776368975639343 2.0 0.5944130420684814 0.49524828791618347 2.0 0.6244328022003174 0.44173842668533325 2.0 0.6461530327796936 0.39674854278564453 2.0 0.4914255440235138 0.5425015091896057 2.0 0.5406351685523987 0.44967103004455566 2.0 0.5715009570121765 0.3866328299045563 2.0 0.5912735462188721 0.33439338207244873 2.0 0.4374378025531769 0.5317022800445557 2.0 0.4691382050514221 0.43613046407699585 2.0 0.4847317636013031 0.3734336495399475 2.0 0.4947887659072876 0.3210740387439728 2.0 0.38581401109695435 0.5396532416343689 2.0 0.3816602826118469 0.4674139618873596 2.0 0.37800124287605286 0.41817647218704224 2.0 0.3763483762741089 0.3745626211166382 2.0"
    ]
    
    results = []
    
    for i, sample in enumerate(five_finger_samples):
        keypoints = parse_yolo_line(sample)
        result = analyze_5_finger_sample(keypoints, f"5 FINGERS SAMPLE {i+1}")
        if result:
            results.append(result)
    
    # Overall results
    print("\n" + "="*60)
    print("🏆 5 FINGERS ANALYSIS RESULTS")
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
    
    print(f"   Samples conflicting with FIST: {fist_conflicts}/{len(results)}")
    print(f"   Samples conflicting with THUMB GESTURE: {thumb_gesture_conflicts}/{len(results)}")
    
    if thumb_gesture_conflicts > 0:
        print(f"   ⚠️  WARNING: {thumb_gesture_conflicts} samples would trigger thumb gesture detection!")
        print(f"   📝 Consider changing thumb gesture condition from 'others_open <= 1' to 'others_open == 0'")

if __name__ == "__main__":
    main() 