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

def test_thresholds():
    """Test different thresholds on 4-finger and 5-finger samples"""
    
    # Sample 4-finger data
    sample_4 = "0 0.5267857142857143 0.5424107142857143 0.42857142857142855 0.6830357142857143 0.45157039165496826 0.8421063423156738 2.0 0.36067548394203186 0.733379065990448 2.0 0.37214258313179016 0.6238514184951782 2.0 0.42217934131622314 0.560577392578125 2.0 0.46660327911376953 0.532593309879303 2.0 0.39138686656951904 0.571943461894989 2.0 0.3683977425098419 0.43300989270210266 2.0 0.35892394185066223 0.34686776995658875 2.0 0.36096256971359253 0.2831936776638031 2.0 0.4731663465499878 0.580169141292572 2.0 0.4818623661994934 0.42446714639663696 2.0 0.49042659997940063 0.32527127861976624 2.0 0.5024362802505493 0.24767401814460754 2.0 0.5401672124862671 0.6127166152000427 2.0 0.5742683410644531 0.47347721457481384 2.0 0.5971888303756714 0.38653793931007385 2.0 0.6179815530776978 0.31917861104011536 2.0 0.5892287492752075 0.6602886319160461 2.0 0.6403735876083374 0.5717918276786804 2.0 0.6716868281364441 0.5157904624938965 2.0 0.69795823097229 0.4650404155254364 2.0"
    
    # Sample 5-finger data
    sample_5 = "0 0.46651785714285715 0.49107142857142855 0.3169642857142857 0.5357142857142857 0.48309236764907837 0.7163426876068115 2.0 0.4174393117427826 0.6634458303451538 2.0 0.38377609848976135 0.5823003053665161 2.0 0.37617403268814087 0.5101341605186462 2.0 0.3530091941356659 0.4554878771305084 2.0 0.438473105430603 0.4833811819553375 2.0 0.44120508432388306 0.3922432065010071 2.0 0.4463641047477722 0.3399854302406311 2.0 0.4518919587135315 0.294249951839447 2.0 0.4861244261264801 0.4816085696220398 2.0 0.4931791126728058 0.3834184408187866 2.0 0.4972662925720215 0.32293981313705444 2.0 0.49901512265205383 0.2714407742023468 2.0 0.5287731289863586 0.49805980920791626 2.0 0.5356495976448059 0.40958815813064575 2.0 0.5379229784011841 0.3564436137676239 2.0 0.5372802019119263 0.31134337186813354 2.0 0.5707579255104065 0.5304220914840698 2.0 0.5823127627372742 0.46903520822525024 2.0 0.584537148475647 0.429551362991333 2.0 0.5842128396034241 0.3944624662399292 2.0"
    
    keypoints_4 = parse_yolo_line(sample_4)
    keypoints_5 = parse_yolo_line(sample_5)
    
    print("🧪 THRESHOLD TESTING")
    print("="*50)
    print("Target: 4-finger should be 4, 5-finger should be 5")
    print()
    
    thresholds = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    
    for threshold in thresholds:
        open_4 = count_open_fingers(keypoints_4, threshold)
        open_5 = count_open_fingers(keypoints_5, threshold)
        
        status_4 = "✅" if len(open_4) == 4 else "❌"
        status_5 = "✅" if len(open_5) == 5 else "❌"
        
        print(f"Threshold {threshold:.2f}: 4-finger={len(open_4)}/5 {status_4} | 5-finger={len(open_5)}/5 {status_5}")
        print(f"                4-finger fingers: {open_4}")
        print(f"                5-finger fingers: {open_5}")
        print()

if __name__ == "__main__":
    test_thresholds() 