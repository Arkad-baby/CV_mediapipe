import cv2
import mediapipe as mp

cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands  # loads the hand solutions
hands = mpHands.Hands(
    max_num_hands=2, min_detection_confidence=0.7
)  # Initialize the hand tracking model
mpDraw = mp.solutions.drawing_utils

while True:
    # frame is BGR image not RGB
    success, frame = cap.read()
    # Convert img of BGR to RGB
    img_RGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if not success:
        break
    results = hands.process(img_RGB)

    # Checking if any hand is detected
    if results.multi_hand_landmarks:
        for hand_LMs in results.multi_hand_landmarks:
            mpDraw.draw_landmarks(frame, hand_LMs, mpHands.HAND_CONNECTIONS)

    cv2.imshow("Hand Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
