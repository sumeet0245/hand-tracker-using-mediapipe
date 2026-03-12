import cv2
import mediapipe as mp

# Initialize models
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75,
    max_num_hands=2)

cap = cv2.VideoCapture(0)

while True:
    suc, img = cap.read()
    if not suc:
        break
    
    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_handedness:
        # Check for both hands
        if len(results.multi_handedness) == 2:
            cv2.putText(img, 'BOTH HANDS', (200, 50), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 255), 2)
        
        for i in results.multi_handedness:
            # Faster direct access: i.classification[0].label
            # Note: MediaPipe labels are 'Left' or 'Right' based on the HAND, not the screen
            label = i.classification[0].label
            
            # Since you flipped the image, the labels might feel "backward" 
            # If "Left" shows up on the right side, swap them below:
            y_pos = 50 if label == "Left" else 100
            cv2.putText(img, f"{label} Hand", (20, y_pos), cv2.FONT_HERSHEY_COMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow('Hand Tracker', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()