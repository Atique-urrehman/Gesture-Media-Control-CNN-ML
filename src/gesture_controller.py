import cv2
import numpy as np
import tensorflow as tf
import json
import os
import time
import keyboard  
from video_controller import actuate_gesture
import mediapipe as mp

def run_inference_engine():
    if not os.path.exists('models/best_model.keras'):
        print("[ERROR] Trained model weights not found. Please train the model first.")
        return
        
    model = tf.keras.models.load_model('models/best_model.keras')
    with open('models/labels.json', 'r') as f:
        labels_map = json.load(f)

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    model_asset_path = 'models/hand_landmarker.task'
    if not os.path.exists(model_asset_path):
        print("Downloading MediaPipe hand landmarker asset tracker file...")
        import urllib.request
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        urllib.request.urlretrieve(url, model_asset_path)

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_asset_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1
    )

    cap = cv2.VideoCapture(0)
    frame_counter = 0
    COOLDOWN_FRAMES = 15 

    stealth_mode = False
    last_toggle_time = 0

    print("\n=======================================================================")
    print("   Live Tracking Inference Engine running successfully.")
    print("   -> Webcam Mirror-Correction Layer: ACTIVE")
    print("   -> Press 'Ctrl+Alt+S' globally to toggle STEALTH MODE (Hide windows)")
    print("   -> Press 'q' inside the UI window to terminate execution")
    print("=======================================================================\n")

    with HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            
            current_time = time.time()
            if keyboard.is_pressed('ctrl+alt+s') and (current_time - last_toggle_time > 0.6):
                stealth_mode = not stealth_mode
                last_toggle_time = current_time
                if stealth_mode:
                    print("[SYSTEM] Stealth Execution Mode: ACTIVATED. Visual windows closed.")
                    cv2.destroyAllWindows()
                else:
                    print("[SYSTEM] Stealth Execution Mode: DEACTIVATED. Restoring user interface.")

            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape
            clean_frame = frame.copy()
            
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            frame_timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            
            detection_result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
            gesture_text = "No Hand Detected"
            hand_label = ""

            if detection_result.hand_landmarks:
                for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
                    
                    # ========================================================
                    # CRITICAL FIX: WEBCAM MIRROR HAND-SWAP INVERSION LAYER
                    
                    raw_mp_label = detection_result.handedness[idx][0].category_name
                    hand_label = "Left" if raw_mp_label == "Right" else "Right"
                    
                    x_coords = [lm.x for lm in hand_landmarks]
                    y_coords = [lm.y for lm in hand_landmarks]
                    
                    xmin, xmax = int(min(x_coords) * w), int(max(x_coords) * w)
                    ymin, ymax = int(min(y_coords) * h), int(max(y_coords) * h)

                    if not stealth_mode:
                        for lm in hand_landmarks:
                            cx_point, cy_point = int(lm.x * w), int(lm.y * h)
                            cv2.circle(frame, (cx_point, cy_point), 3, (0, 255, 0), -1)

                    # Square Bounding Box Setup
                    center_x, center_y = (xmin + xmax) // 2, (ymin + ymax) // 2
                    box_size = max(xmax - xmin, ymax - ymin) + 40 
                    half_size = box_size // 2
                    
                    x1 = max(0, center_x - half_size)
                    y1 = max(0, center_y - half_size)
                    x2 = min(w, center_x + half_size)
                    y2 = min(h, center_y + half_size)

                    hand_roi = clean_frame[y1:y2, x1:x2]
                    
                    if hand_roi.size > 0:
                        # Landmark-Guided Background Isolation Mask
                        roi_h, roi_w = hand_roi.shape[:2]
                        hand_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
                        
                        local_pts = []
                        for lm in hand_landmarks:
                            lx = int(lm.x * w) - x1
                            ly = int(lm.y * h) - y1
                            local_pts.append((lx, ly))
                            
                        palm_indices = [0, 1, 5, 9, 13, 17]
                        palm_pts = np.array([local_pts[i] for i in palm_indices], dtype=np.int32)
                        cv2.fillConvexPoly(hand_mask, palm_pts, 255)
                        
                        finger_linkages = [
                            (1,2), (2,3), (3,4),       
                            (5,6), (6,7), (7,8),       
                            (9,10), (10,11), (11,12),  
                            (13,14), (14,15), (15,16), 
                            (17,18), (18,19), (19,20)  
                        ]
                        for start, end in finger_linkages:
                            cv2.line(hand_mask, local_pts[start], local_pts[end], 255, thickness=16)
                            
                        mask_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                        hand_mask = cv2.dilate(hand_mask, mask_kernel)
                        
                        gray_roi = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2GRAY)
                        isolated_gray_roi = cv2.bitwise_and(gray_roi, gray_roi, mask=hand_mask)
                        
                        blurred_roi = cv2.GaussianBlur(isolated_gray_roi, (5, 5), 0)
                        _, thresholded_roi = cv2.threshold(blurred_roi, 15, 255, cv2.THRESH_BINARY)
                        
                        if not stealth_mode:
                            cv2.imshow('What the CNN Sees (Binary)', thresholded_roi)

                        resized_roi = cv2.resize(thresholded_roi, (64, 64))
                        input_tensor = np.expand_dims(np.expand_dims(resized_roi, axis=-1), axis=0)

                        predictions = model.predict(input_tensor, verbose=0)
                        class_idx = np.argmax(predictions)
                        confidence = predictions[0][class_idx]

                        if confidence > 0.75:
                            candidate_gesture = labels_map[str(class_idx)]
                            
                            # Hybrid Geometric Guardrail verification
                            extended_fingers = 0
                            if hand_landmarks[8].y < hand_landmarks[6].y: extended_fingers += 1   
                            if hand_landmarks[12].y < hand_landmarks[10].y: extended_fingers += 1 
                            if hand_landmarks[16].y < hand_landmarks[14].y: extended_fingers += 1 
                            if hand_landmarks[20].y < hand_landmarks[18].y: extended_fingers += 1 
                            
                            # Checked via calibrated real-world orientation tags
                            if hand_label == "Right":
                                if hand_landmarks[4].x > hand_landmarks[3].x: extended_fingers += 1
                            else:
                                if hand_landmarks[4].x < hand_landmarks[3].x: extended_fingers += 1

                            is_verified = True
                            if candidate_gesture == "Normal" and extended_fingers < 4:
                                is_verified = False
                                gesture_text = f"Blocked: Noise Filtered ({extended_fingers}F)"
                            elif candidate_gesture == "Stop" and extended_fingers > 2:
                                is_verified = False
                                gesture_text = "Blocked: Unstable Fist Shape"

                            if is_verified:
                                gesture_text = candidate_gesture
                                if frame_counter == 0:
                                    actuate_gesture(gesture_text, hand_label)
                                    frame_counter = COOLDOWN_FRAMES
                        else:
                            gesture_text = f"Uncertain ({confidence*100:.0f}%)"

                    if not stealth_mode:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

            if frame_counter > 0:
                frame_counter -= 1

            if not stealth_mode:
                cv2.putText(frame, f"Gesture: {gesture_text} ({hand_label if detection_result.hand_landmarks else ''})", 
                            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow('System Control Interface', frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                time.sleep(0.01)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_inference_engine()