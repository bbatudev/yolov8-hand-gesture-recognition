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

def analyze_four_finger_sample(keypoints, sample_name):
    """Analyze a single 4-finger gesture sample"""
    print(f"\n👆 {sample_name} ANALYSIS:")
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
    
    tips = [thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip]
    finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
    
    print(f"📍 Main Coordinates:")
    print(f"   Wrist: [{wrist[0]:.4f}, {wrist[1]:.4f}]")
    for name, tip in zip(finger_names, tips):
        print(f"   {name:12}: [{tip[0]:.4f}, {tip[1]:.4f}]")
    
    print(f"\n📏 Distances from Wrist:")
    distances = []
    for name, tip in zip(finger_names, tips):
        dist = np.linalg.norm(tip - wrist)
        distances.append(dist)
        print(f"   {name:12}: {dist:.4f}")
    
    avg_distance = np.mean(distances)
    max_distance = max(distances)
    min_distance = min(distances)
    
    print(f"\n📊 Statistics:")
    print(f"   Average distance: {avg_distance:.4f}")
    print(f"   Maximum distance: {max_distance:.4f}")
    print(f"   Minimum distance: {min_distance:.4f}")
    print(f"   Standard deviation: {np.std(distances):.4f}")
    
    # Palm length
    palm_length = np.linalg.norm(index_tip - pinky_tip)
    print(f"   Palm length: {palm_length:.4f}")
    
    # Normalized distances (relative to palm length)
    print(f"\n🔍 Normalized Distances:")
    norm_distances = [d / palm_length for d in distances]
    for name, norm_dist in zip(finger_names, norm_distances):
        print(f"   {name:12}: {norm_dist:.4f}")
    
    print(f"   Norm average: {np.mean(norm_distances):.4f}")
    print(f"   Norm maximum: {max(norm_distances):.4f}")
    
    # Finger status analysis (which fingers are "up")
    print(f"\n🖐️ Finger Status Analysis:")
    threshold = 0.3  # Test different thresholds
    
    for thresh in [0.2, 0.3, 0.4, 0.5]:
        open_fingers = []
        for i, (name, tip) in enumerate(zip(finger_names, tips)):
            distance = np.linalg.norm(tip - wrist)
            if distance > thresh * palm_length:
                open_fingers.append(i)
        
        finger_status = [i in open_fingers for i in range(5)]
        status_str = "".join(["↑" if status else "↓" for status in finger_status])
        print(f"   Threshold {thresh:.1f}: {status_str} ({len(open_fingers)} fingers) -> {[finger_names[i] for i in open_fingers]}")
    
    # Test current fist algorithm
    print(f"\n🧪 Current Algorithm Tests:")
    
    # Test 1: Current fist detection (should fail for 4 fingers)
    test1 = all(d < 0.6 for d in distances) and np.mean(distances) < 0.35
    print(f"   Fist test (max<0.6, avg<0.35): {'✅ FIST' if test1 else '❌ NOT FIST'}")
    
    # Test 2: Number of open fingers with different thresholds
    for thresh in [0.2, 0.3, 0.4]:
        open_count = sum(1 for i, tip in enumerate(tips) if np.linalg.norm(tip - wrist) > thresh * palm_length)
        expected = "4 FINGERS" if open_count == 4 else f"{open_count} FINGERS"
        print(f"   Open fingers (thresh {thresh:.1f}): {open_count} -> {expected}")
    
    return {
        'distances': distances,
        'norm_distances': norm_distances,
        'avg_distance': avg_distance,
        'max_distance': max_distance,
        'palm_length': palm_length,
        'thumb_distance': distances[0],
        'other_fingers_avg': np.mean(distances[1:])  # Average of index, middle, ring, pinky
    }

def main():
    """Main analysis function"""
    print("🖐️ 4-FINGER GESTURE ANALYSIS (Thumb Down)")
    print("="*60)
    
    # All 6 four-finger samples
    four_finger_samples = [
        "0 0.49776785714285715 0.5580357142857143 0.38839285714285715 0.45535714285714285 0.6476854085922241 0.4495776891708374 2.0 0.6068742275238037 0.5444148778915405 2.0 0.5345858931541443 0.6285991668701172 2.0 0.4662683308124542 0.6894859075546265 2.0 0.4314531981945038 0.7422375679016113 2.0 0.4226745665073395 0.577558696269989 2.0 0.3490372896194458 0.5627253651618958 2.0 0.42042168974876404 0.5508118271827698 2.0 0.4703454077243805 0.5513638257980347 2.0 0.42485684156417847 0.5065386295318604 2.0 0.34977346658706665 0.48818209767341614 2.0 0.4432142972946167 0.49368375539779663 2.0 0.4817694127559662 0.5098583698272705 2.0 0.4419344365596771 0.4448246359825134 2.0 0.38677331805229187 0.425559937953949 2.0 0.4674024283885956 0.44151821732521057 2.0 0.49551519751548767 0.4573485851287842 2.0 0.4678940176963806 0.38683563470840454 2.0 0.4297647476196289 0.3760214149951935 2.0 0.4852733314037323 0.39363622665405273 2.0 0.5054479837417603 0.40875524282455444 2.0",
        
        "0 0.5513392857142857 0.5558035714285714 0.47767857142857145 0.6383928571428571 0.35937899351119995 0.36033424735069275 2.0 0.40506577491760254 0.5221178531646729 2.0 0.4797532558441162 0.6341996192932129 2.0 0.493385910987854 0.7414544820785522 2.0 0.4635956883430481 0.8344123363494873 2.0 0.6234959363937378 0.5227558612823486 2.0 0.7009844183921814 0.5994722843170166 2.0 0.6005859971046448 0.5965331792831421 2.0 0.5546114444732666 0.5518200397491455 2.0 0.6409705877304077 0.45674970746040344 2.0 0.7200376987457275 0.5384341478347778 2.0 0.5929225087165833 0.5274422764778137 2.0 0.5598357915878296 0.46607309579849243 2.0 0.6558102369308472 0.3773097097873688 2.0 0.7469521164894104 0.4676057696342468 2.0 0.6173184514045715 0.46619632840156555 2.0 0.579416811466217 0.40324026346206665 2.0 0.6642577052116394 0.28177404403686523 2.0 0.7411611080169678 0.3748536705970764 2.0 0.6535525918006897 0.3972855806350708 2.0 0.6141600608825684 0.3532131612300873 2.0",
        
        "0 0.47767857142857145 0.5200892857142857 0.29464285714285715 0.38839285714285715 0.581429123878479 0.3858186602592468 2.0 0.5761637687683105 0.4769720435142517 2.0 0.5473792552947998 0.555802583694458 2.0 0.5221396684646606 0.6184450387954712 2.0 0.5149034261703491 0.6735988855361938 2.0 0.4536500871181488 0.5058561563491821 2.0 0.411867618560791 0.5517613291740417 2.0 0.44611629843711853 0.541568398475647 2.0 0.47153985500335693 0.520775318145752 2.0 0.42745113372802734 0.45625779032707214 2.0 0.3808611035346985 0.5033841133117676 2.0 0.4163239002227783 0.4988614320755005 2.0 0.44425904750823975 0.4791785180568695 2.0 0.41702380776405334 0.4109966456890106 2.0 0.3778509199619293 0.4559095501899719 2.0 0.40472108125686646 0.45472756028175354 2.0 0.42907944321632385 0.43821588158607483 2.0 0.4150620996952057 0.3717573285102844 2.0 0.3840101361274719 0.4076281189918518 2.0 0.40706074237823486 0.41157475113868713 2.0 0.42742985486984253 0.39886370301246643 2.0",
        
        "0 0.41517857142857145 0.6205357142857143 0.36607142857142855 0.5178571428571429 0.5562975406646729 0.45642346143722534 2.0 0.5161887407302856 0.5835921764373779 2.0 0.44175267219543457 0.6781147122383118 2.0 0.3893021047115326 0.7586705684661865 2.0 0.3836539387702942 0.8360689282417297 2.0 0.29993483424186707 0.6299698352813721 2.0 0.31048452854156494 0.6125504374504089 2.0 0.36002492904663086 0.5937333106994629 2.0 0.39347732067108154 0.5887698531150818 2.0 0.2800241708755493 0.5517120957374573 2.0 0.30451828241348267 0.5481493473052979 2.0 0.35232704877853394 0.5391369462013245 2.0 0.387451171875 0.5326358079910278 2.0 0.28501421213150024 0.47416365146636963 2.0 0.31035274267196655 0.48687997460365295 2.0 0.3506096601486206 0.48046690225601196 2.0 0.3863299489021301 0.47513726353645325 2.0 0.3015710413455963 0.4065670669078827 2.0 0.31338992714881897 0.4233587384223938 2.0 0.35040202736854553 0.4242832660675049 2.0 0.3800774812698364 0.422151654958725 2.0",
        
        "0 0.5089285714285714 0.6294642857142857 0.35714285714285715 0.5 0.37943172454833984 0.4357130527496338 2.0 0.38623595237731934 0.5664191246032715 2.0 0.43959861993789673 0.6746436357498169 2.0 0.4837951064109802 0.7616151571273804 2.0 0.47514447569847107 0.8350104689598083 2.0 0.5324891209602356 0.6536110639572144 2.0 0.6098737120628357 0.6691423654556274 2.0 0.5724483132362366 0.6515397429466248 2.0 0.5297112464904785 0.6413767337799072 2.0 0.5677833557128906 0.5757660269737244 2.0 0.6324480175971985 0.5962145328521729 2.0 0.5919903516769409 0.5803239941596985 2.0 0.5508736968040466 0.5669727325439453 2.0 0.5899541974067688 0.49655187129974365 2.0 0.639056921005249 0.5195922255516052 2.0 0.6039892435073853 0.510776162147522 2.0 0.5653027892112732 0.50100177526474 2.0 0.6007822155952454 0.424257755279541 2.0 0.6461306810379028 0.4550591707229614 2.0 0.6120004653930664 0.45045098662376404 2.0 0.5781884789466858 0.44218844175338745 2.0",
        
        "0 0.5044642857142857 0.5803571428571429 0.36607142857142855 0.5267857142857143 0.37007713317871094 0.41154229640960693 2.0 0.4009784460067749 0.5313998460769653 2.0 0.4554947316646576 0.6316090822219849 2.0 0.4811929166316986 0.7264130711555481 2.0 0.46399444341659546 0.7999953031539917 2.0 0.5694491267204285 0.5914244651794434 2.0 0.6396031975746155 0.5875495672225952 2.0 0.5955002903938293 0.5793212652206421 2.0 0.5571611523628235 0.5781612396240234 2.0 0.5902025699615479 0.508642852306366 2.0 0.6454054713249207 0.526143491268158 2.0 0.6063035726547241 0.5200299024581909 2.0 0.5664284825325012 0.5111774802207947 2.0 0.5960293412208557 0.430184543132782 2.0 0.6337118744850159 0.4587297737598419 2.0 0.6015521883964539 0.45441704988479614 2.0 0.563324511051178 0.4455024302005768 2.0 0.5919679403305054 0.3627927303314209 2.0 0.6195950508117676 0.3943580389022827 2.0 0.5867513418197632 0.39226922392845154 2.0 0.5553789734840393 0.3856131434440613 2.0"
    ]
    
    results = []
    
    for i, sample in enumerate(four_finger_samples):
        keypoints = parse_yolo_line(sample)
        result = analyze_four_finger_sample(keypoints, f"4-FINGER SAMPLE {i+1}")
        if result:
            results.append(result)
    
    # Overall results
    print("\n" + "="*60)
    print("🏆 OVERALL RESULTS AND RECOMMENDATIONS")
    print("="*60)
    
    if not results:
        print("❌ No successful analysis!")
        return
    
    all_thumb_distances = [r['thumb_distance'] for r in results]
    all_other_fingers_avg = [r['other_fingers_avg'] for r in results]
    all_max_distances = [r['max_distance'] for r in results]
    all_avg_distances = [r['avg_distance'] for r in results]
    
    print(f"\n📈 All Sample Statistics:")
    for i, (thumb_dist, other_avg, max_dist, avg_dist) in enumerate(zip(all_thumb_distances, all_other_fingers_avg, all_max_distances, all_avg_distances)):
        print(f"   Sample {i+1}: Thumb={thumb_dist:.4f}, Others avg={other_avg:.4f}, Max={max_dist:.4f}, Avg={avg_dist:.4f}")
    
    # Statistics
    thumb_avg = np.mean(all_thumb_distances)
    thumb_max = max(all_thumb_distances)
    others_avg = np.mean(all_other_fingers_avg)
    others_min = min(all_other_fingers_avg)
    
    print(f"\n📊 Key Findings:")
    print(f"   Thumb distance average: {thumb_avg:.4f}")
    print(f"   Thumb distance maximum: {thumb_max:.4f}")
    print(f"   Other fingers average: {others_avg:.4f}")
    print(f"   Other fingers minimum: {others_min:.4f}")
    print(f"   Thumb vs Others ratio: {thumb_avg/others_avg:.2f}")
    
    # Recommended thresholds
    print(f"\n🎯 RECOMMENDED DETECTION ALGORITHM:")
    print(f"   1. Thumb should be DOWN: distance < {thumb_max * 1.1:.3f}")
    print(f"   2. Other 4 fingers UP: average > {others_min * 0.9:.3f}")
    print(f"   3. Alternative: Count fingers with threshold 0.3")
    
    print(f"\n🔧 CODE UPDATE FOR 4-FINGER DETECTION:")
    print(f"   thumb_dist = np.linalg.norm(thumb_tip - wrist)")
    print(f"   others_avg = np.mean([np.linalg.norm(tip - wrist) for tip in [index_tip, middle_tip, ring_tip, pinky_tip]])")
    print(f"   if thumb_dist < {thumb_max * 1.1:.3f} and others_avg > {others_min * 0.9:.3f}:")
    print(f"       return '4'")

if __name__ == "__main__":
    main() 