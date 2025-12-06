import cv2
import numpy as np
import mediapipe as mp
from skimage.feature import local_binary_pattern

# Parameters
EAR_THRESHOLD = 0.21
LBP_POINTS = 8
LBP_RADIUS = 1
TEXTURE_THRESHOLD = 0.20


class SimpleLivenessDetector:
    LEFT_EYE = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    def __init__(self):
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True
        )
        self.blink_count = 0
        self.blink_state = False

    def eye_aspect_ratio(self, lm, eye_points):
        pts = np.array([lm[p] for p in eye_points])
        A = np.linalg.norm(pts[1] - pts[5])
        B = np.linalg.norm(pts[2] - pts[4])
        C = np.linalg.norm(pts[0] - pts[3])
        return (A + B) / (2.0 * C) if C != 0 else 0

    def texture_score(self, face_gray):
        lbp = local_binary_pattern(face_gray, LBP_POINTS, LBP_RADIUS, method="uniform")
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, LBP_POINTS + 3))
        hist = hist.astype("float") / (hist.sum() + 1e-7)
        return hist[0]  # Uniformity score

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)
        h, w, _ = frame.shape

        if not result.multi_face_landmarks:
            return "no_face"

        lm = result.multi_face_landmarks[0]
        points = np.array([(int(l.x * w), int(l.y * h)) for l in lm.landmark])

        # Blink detection
        ear_left = self.eye_aspect_ratio(points, self.LEFT_EYE)
        ear_right = self.eye_aspect_ratio(points, self.RIGHT_EYE)
        ear = (ear_left + ear_right) / 2

        if ear < EAR_THRESHOLD:
            if not self.blink_state:
                self.blink_state = True
        else:
            if self.blink_state:
                self.blink_count += 1
                self.blink_state = False

        # Texture (spoof check)
        x, y, w_eye, h_eye = cv2.boundingRect(points[self.LEFT_EYE + self.RIGHT_EYE])
        eye_region = frame[y:y+h_eye, x:x+w_eye]
        eye_region = cv2.resize(cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY), (64, 64))
        texture = self.texture_score(eye_region)

        # Decide liveness
        if self.blink_count >= 1 and texture < TEXTURE_THRESHOLD:
            return "real"
        else:
            return "spoof"


def main():
    cap = cv2.VideoCapture(0)
    detector = SimpleLivenessDetector()

    print("Starting simple liveness detection... Press ESC to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        status = detector.process(frame)

        color = (0,255,0) if status == "real" else (0,0,255)
        text = f"Liveness: {status.upper()}"

        cv2.putText(frame, text, (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.imshow("Liveness Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
