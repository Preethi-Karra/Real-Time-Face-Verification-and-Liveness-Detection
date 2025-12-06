AI-Powered Face Verification & Liveness Detection System
A production-ready Computer Vision application that performs Face Detection, Face Recognition, and Liveness Detection in real time using YuNet and SFace pretrained models, integrated with a FastAPI backend.
This system verifies whether a live user matches the registered identity and protects exam-proctoring platforms from spoofing attempts such as printed photos, videos, and digital screen attacks.

Key Features
1. Real-Time Face Detection (YuNet)
•	High-speed and accurate detection
•	Optimized for real-time performance
•	Detects bounding boxes in frames from webcam/video

3. Face Verification using SFace
•	Extracts face embeddings and calculates similarity
•	Euclidean distance metric for comparison
•	Matching Decision Logic:
o	distance < 70 → Verified / Same Person
o	distance > 70 → Different Person / Spoof

5. Liveness Detection
Prevents spoofing attempts using:
•	Printed photos
•	Phone / laptop screen playback
•	Recorded video attacks
•	3D mask attempts
Uses texture analysis, depth cues & embedding variation.

6. FastAPI Backend
Exposes REST APIs for:
•	Registering user face images
•	Retrieving stored face data
•	Live face verification
•	Liveness detection
•	Returns JSON responses

