from ultralytics import YOLO
import cv2
import numpy as np

def count_open_fingers(keypoints, threshold=0.3):
    """Count open fingers - more sensitive"""
    wrist = keypoints[0]
    tips = [keypoints[4], keypoints[8], keypoints[12], keypoints[16], keypoints[20]]
    palm_length = np.linalg.norm(keypoints[8] - keypoints[20])
    open_fingers = []
    for i, tip in enumerate(tips):
        distance = np.linalg.norm(tip - wrist)
        if distance > threshold * palm_length:
            open_fingers.append(i)  # 0:Thumb, 1:Index, 2:Middle, 3:Ring, 4:Pinky
    return open_fingers

def gesture_classifier(keypoints, frame_width=640, frame_height=480):
    """Gesture classification - Fixed thumb detection logic"""
    if len(keypoints) < 21:
        return "none"
    
    # IMPORTANT: Normalize pixel coordinates (0-1 range)
    normalized_keypoints = keypoints.copy()
    normalized_keypoints[:, 0] = keypoints[:, 0] / frame_width   # Normalize X coordinates
    normalized_keypoints[:, 1] = keypoints[:, 1] / frame_height  # Normalize Y coordinates
    
    wrist = normalized_keypoints[0]
    thumb_tip = normalized_keypoints[4]
    index_tip = normalized_keypoints[8]
    middle_tip = normalized_keypoints[12]
    ring_tip = normalized_keypoints[16]
    pinky_tip = normalized_keypoints[20]
    palm_length = np.linalg.norm(index_tip - pinky_tip)

    # Calculate distances for all fingers
    tips = [thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip]
    distances = [np.linalg.norm(tip - wrist) for tip in tips]
    max_distance = max(distances)
    avg_distance = np.mean(distances)
    
    # Specific finger distances for thumb analysis
    thumb_distance = distances[0]
    other_fingers_avg = np.mean(distances[1:])  # index, middle, ring, pinky
    
    # Y-COORDINATE ANALYSIS (thumb position relative to wrist)
    thumb_y_diff = thumb_tip[1] - wrist[1]  # Negative = thumb above wrist, Positive = thumb below
    
    # Count open fingers first
    open_fingers = count_open_fingers(normalized_keypoints, threshold=0.3)
    open_fingers_no_thumb = [f for f in open_fingers if f != 0]
    total_open = len(open_fingers)
    others_open = len(open_fingers_no_thumb)
    
    # Check if it's likely a fist first (all fingers close)
    if max_distance < 0.35 and avg_distance < 0.25:
        return "fist"
    
    # PRIORITY 1: THUMB GESTURES (only when other fingers are mostly closed!)
    if thumb_distance > 0.3 and others_open <= 1:  # Thumb extended, others mostly closed
        
        # THUMBS UP: Thumb is above wrist (negative Y difference)
        if thumb_y_diff < -0.05:  # Thumb is clearly above wrist
            return "thumbs_up"
        
        # THUMBS DOWN: Thumb is below wrist (positive Y difference) 
        elif thumb_y_diff > 0.05:  # Thumb is clearly below wrist
            return "thumbs_down"
    
    # PRIORITY 2: MULTI-FINGER GESTURES
    if total_open >= 4:  # 4 or 5 fingers open
        if others_open == 4 and 0 not in open_fingers:  # 4 fingers, no thumb
            # Check thumb position for thumbs down + 4 fingers
            if thumb_y_diff > 0.05:  # Thumb down
                return "4"
            else:
                return "4"  # Default to 4
        elif total_open == 5:
            return "5"  # All 5 fingers
        elif total_open == 4:
            return "4"  # Any 4 fingers
    
    # PRIORITY 3: Other specific gestures
    elif total_open == 3:
        if 1 in open_fingers and 2 in open_fingers and 3 in open_fingers:
            return "3"
        elif 0 in open_fingers and 1 in open_fingers and 4 in open_fingers:
            return "bozkurt"
        else:
            return "3"
    elif total_open == 2:
        if 0 in open_fingers and 4 in open_fingers:  # Thumb + pinky
            return "shaka_call_me"
        elif 1 in open_fingers and 4 in open_fingers:  # Index + pinky
            return "rock"
        elif 1 in open_fingers and 2 in open_fingers:  # Index + middle
            return "2"
        else:
            return "2"
    elif total_open == 1:
        if 0 in open_fingers:  # Only thumb
            return "thumbs_up"
        elif 1 in open_fingers:  # Only index
            return "1"
        else:
            return "1"
    elif total_open == 0:
        return "fist"
    
    return "none"

def draw_gesture_text(frame, gesture, position):
    """Display gesture name on screen"""
    gesture_names = {
        "thumbs_up": "Thumbs Up",
        "thumbs_down": "Thumbs Down",
        "fist": "Fist",
        "bozkurt": "Bozkurt",
        "rock": "Rock",
        "shaka_call_me": "Shaka",
        "1": "One",
        "2": "Two", 
        "3": "Three",
        "4": "Four",
        "5": "Five",
        "none": "Unknown"
    }
    
    text = gesture_names.get(gesture, gesture)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    color = (0, 255, 0)  # Green
    thickness = 3
    
    # Background box
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    cv2.rectangle(frame, (position[0]-10, position[1]-text_size[1]-15), 
                  (position[0]+text_size[0]+10, position[1]+10), (0, 0, 0), -1)
    
    cv2.putText(frame, text, position, font, font_scale, color, thickness)

def draw_debug_info(frame, keypoints, gesture, position, frame_width=640, frame_height=480):
    """Display debug information - with Y coordinate analysis"""
    if len(keypoints) >= 21:
        # Normalize
        norm_keypoints = keypoints.copy()
        norm_keypoints[:, 0] = keypoints[:, 0] / frame_width
        norm_keypoints[:, 1] = keypoints[:, 1] / frame_height
        
        wrist = norm_keypoints[0]
        thumb_tip = norm_keypoints[4]
        tips = [norm_keypoints[4], norm_keypoints[8], norm_keypoints[12], norm_keypoints[16], norm_keypoints[20]]
        distances = [np.linalg.norm(tip - wrist) for tip in tips]
        max_dist = max(distances)
        avg_dist = np.mean(distances)
        
        # Thumb position analysis
        thumb_dist = distances[0]
        others_avg = np.mean(distances[1:])
        
        # Y coordinate analysis
        thumb_y_diff = thumb_tip[1] - wrist[1]
        
        # Count open fingers
        open_fingers = count_open_fingers(norm_keypoints, threshold=0.3)
        
        # Show which test would trigger
        fist_test = max_dist < 0.35 and avg_dist < 0.25
        thumb_extended = thumb_dist > 0.3
        thumbs_up_test = thumb_extended and thumb_y_diff < -0.05
        thumbs_down_test = thumb_extended and thumb_y_diff > 0.05
        
        debug_text = f"Thumb:{thumb_dist:.3f} Y-diff:{thumb_y_diff:.3f}"
        cv2.putText(frame, debug_text, (position[0], position[1] + 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Show test results  
        test_text = f"👍:{thumbs_up_test} 👎:{thumbs_down_test} ✊:{fist_test}"
        cv2.putText(frame, test_text, (position[0], position[1] + 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        
        # Show open finger count
        finger_text = f"Open: {len(open_fingers)}/5 (ext:{thumb_extended})"
        cv2.putText(frame, finger_text, (position[0], position[1] + 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)

# Load model - with low confidence
model = YOLO('runs/pose/train/weights/best.pt')

# Start webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Y-COORDINATE Gesture Recognition - Thumb Position!")
print("Thumbs UP: Y-diff < -0.05 (thumb above wrist)")
print("Thumbs DOWN: Y-diff > 0.05 (thumb below wrist)")  
print("Fist: max<0.35, avg<0.25")
print("Recognized: Thumbs Up/Down, Fist, Bozkurt, Rock, Shaka, 1-5")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Get frame dimensions
    frame_height, frame_width = frame.shape[:2]
    
    # Enhance image quality
    frame = cv2.convertScaleAbs(frame, alpha=1.3, beta=40)
    
    # LOW confidence detection
    results = model(frame, conf=0.15, imgsz=640, verbose=False)
    
    # For each detected hand
    for result in results:
        if result.keypoints is not None:
            for keypoint in result.keypoints.data:
                kpts = keypoint.cpu().numpy()
                
                if len(kpts) >= 21:
                    keypoints_2d = kpts[:21, :2]
                    
                    # Gesture classification (with frame dimensions)
                    gesture = gesture_classifier(keypoints_2d, frame_width, frame_height)
                    
                    # Show result
                    center_x = int(np.mean(keypoints_2d[:, 0]))
                    center_y = int(np.mean(keypoints_2d[:, 1]))
                    
                    # Show gesture name
                    draw_gesture_text(frame, gesture, (center_x, center_y - 50))
                    
                    # Show debug info (with frame dimensions)
                    draw_debug_info(frame, keypoints_2d, gesture, (center_x, center_y), frame_width, frame_height)
    
    # Draw keypoints
    annotated_frame = results[0].plot() if results else frame
    
    # Add tip
    cv2.putText(annotated_frame, "Y-COORDINATE BASED THUMB DETECTION", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    cv2.imshow('Fixed Gesture Recognition', annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()