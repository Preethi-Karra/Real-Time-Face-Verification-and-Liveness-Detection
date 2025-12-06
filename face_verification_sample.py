import cv2
import numpy as np

# ----------------------------
# Load YuNet (Face Detection)
# ----------------------------
face_detector = cv2.FaceDetectorYN.create(
    "face_detection_yunet_2023mar.onnx",
    "",
    (320, 320)
)

# ----------------------------
# Load SFace (Face Embedding)
# ----------------------------
face_recognizer = cv2.FaceRecognizerSF.create(
    "face_recognition_sface_2021dec.onnx",
    ""
)

# ----------------------------
# Utility: Get face embedding
# ----------------------------
def get_embedding(image):
    faces = face_detector.detect(image)
    if faces[1] is None:
        return None

    # take the first detected face
    face = faces[1][0]
    aligned_face = face_recognizer.alignCrop(image, face)
    embedding = face_recognizer.feature(aligned_face)

    return embedding

# ----------------------------
# Utility: Compare embeddings
# ----------------------------
def compare_embeddings(embed1, embed2, threshold=0.70):
    distance = np.linalg.norm(embed1 - embed2)
    if distance < threshold:
        return "Match", distance
    else:
        return "Not Match", distance

# ----------------------------
# Example usage
# ----------------------------
img_reg = cv2.imread("registered.jpg")
img_live = cv2.imread("live.jpg")

emb1 = get_embedding(img_reg)
emb2 = get_embedding(img_live)

if emb1 is None or emb2 is None:
    print("Face not detected in one of the images.")
else:
    result, dist = compare_embeddings(emb1, emb2)
    print(f"Result: {result} | Distance: {dist:.2f}")
