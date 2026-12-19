import urllib.request
import os

model_dir = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(model_dir, exist_ok=True)

url1 = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
url2 = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'

face_landmarker_path = os.path.join(model_dir, 'face_landmarker.task')
hand_landmarker_path = os.path.join(model_dir, 'hand_landmarker.task')

print("Downloading face_landmarker.task...")
urllib.request.urlretrieve(url1, face_landmarker_path)
print("Downloading hand_landmarker.task...")
urllib.request.urlretrieve(url2, hand_landmarker_path)

print("Downloads completed!")