import os
import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_CANDIDATES = ["best_model.keras", "model.keras", "model.h5"]

def _find_model():
    for name in MODEL_CANDIDATES:
        p = os.path.join(HERE, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Place one of {MODEL_CANDIDATES} in {HERE}")

MODEL_PATH = _find_model()
MODEL = load_model(MODEL_PATH)

# OpenCV Haar cascade
CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
if not os.path.exists(CASCADE_PATH):
    raise FileNotFoundError(f"Haar cascade not found at: {CASCADE_PATH}")
FACE_DETECTOR = cv2.CascadeClassifier(CASCADE_PATH)

EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
IMG_SIZE = 48

def infer_image(bgr_frame: np.ndarray):
    """
    Input: BGR image (OpenCV)
    Output: list of {box:[x,y,w,h], label, conf}
    """
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_DETECTOR.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))

    results = []
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        roi = roi_gray.astype("float32") / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis=0)  # (1,48,48,1)

        preds = MODEL.predict(roi, verbose=0)[0]
        idx = int(np.argmax(preds))
        label = EMOTION_LABELS[idx]
        conf = float(np.max(preds))
        results.append({"box": [int(x), int(y), int(w), int(h)], "label": label, "conf": conf})
    return results
