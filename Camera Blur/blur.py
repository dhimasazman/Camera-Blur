import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)
def is_finger_extended(landmarks, tip_id: int, pip_id: int) -> bool:
 
    return landmarks[tip_id].y < landmarks[pip_id].y


def is_peace_sign(hand_landmarks) -> bool:

    lm = hand_landmarks.landmark

    index_extended = is_finger_extended(lm, 8, 6)
    middle_extended = is_finger_extended(lm, 12, 10)
    ring_extended = is_finger_extended(lm, 16, 14)
    pinky_extended = is_finger_extended(lm, 20, 18)

    return (
        index_extended
        and middle_extended
        and not ring_extended
        and not pinky_extended
    )


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Tidak bisa mengakses kamera. Pastikan kamera tidak dipakai aplikasi lain.")
        return

    print("Kamera aktif. Tunjukkan gestur ✌️ ke kamera. Tekan 'q' untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal membaca frame dari kamera.")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        peace_detected = False

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                if is_peace_sign(hand_landmarks):
                    peace_detected = True
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

        if peace_detected:
            frame = cv2.GaussianBlur(frame, (35, 35), 0)
            status_text, color = "Foto Kita Blur", (0, 0, 255)
        else:
            status_text, color = "Normal", (0, 255, 0)

        cv2.putText(
            frame, status_text, (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
        )

        cv2.imshow("Peace Sign Blur Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()