import io
import time
from typing import List
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import cv2

from model_loader import infer_image
from suggestions import suggestion_for

app = FastAPI(title="Emotion Web API", version="1.0")

# CORS for local dev (adjust for prod)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class FacePred(BaseModel):
    box: List[int]   # [x,y,w,h]
    label: str
    conf: float
    suggestion: str

class PredictResponse(BaseModel):
    ts: float
    faces: List[FacePred]

@app.get("/health")
def health():
    return {"ok": True, "ts": time.time()}

@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    """
    Accepts a single image (JPEG/PNG). Returns boxes, labels, conf, suggestions.
    """
    raw = await file.read()
    img_array = np.frombuffer(raw, np.uint8)
    bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if bgr is None:
        return PredictResponse(ts=time.time(), faces=[])

    dets = infer_image(bgr)
    faces = [
        FacePred(
            box=d["box"],
            label=d["label"],
            conf=float(d["conf"]),
            suggestion=suggestion_for(d["label"], float(d["conf"]))
        )
        for d in dets
    ]
    return PredictResponse(ts=time.time(), faces=faces)
