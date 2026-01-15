import cv2
import mediapipe as mp
import os
import csv

LABEL = "Z"   
DATASET_PATH = f"dataset/{LABEL}"

os.makedirs(DATASET_PATH, exist_ok=True)

mp_hands = mp.solutions.hands
cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    sample_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                data = []
                for lm in hand_landmarks.landmark:
                    data.extend([lm.x, lm.y, lm.z])

                file_path = os.path.join(
                    DATASET_PATH, f"{LABEL}_{sample_count}.csv"
                )

                with open(file_path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(data)

                sample_count += 1
                print(f"Saved sample {sample_count}")

        cv2.imshow("Dataset Collection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
