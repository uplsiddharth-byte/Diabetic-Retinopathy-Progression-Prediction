"""DR screening prototype: upload a fundus photo, get DR yes/no, grade and a Grad-CAM map.

Run from the project root:  uvicorn app.main:app --reload
"""
import json
import os
import sys

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_utils import GRADE_NAMES, build_model, crop_fundus, decide, load_rgb, looks_like_fundus, png_base64, predict_with_gradcam  # noqa: E402

MODEL_PATH = os.path.join(HERE, "model", "current_grade_resnet18.pth")
METRICS_PATH = os.path.join(HERE, "model", "metrics.json")
MAX_BYTES = 10 * 1024 * 1024

model = build_model()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()
with open(METRICS_PATH) as f:
    METRICS = json.load(f)

app = FastAPI(title="Fovea: DR screening prototype")
app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


@app.get("/")
def landing():
    return FileResponse(os.path.join(HERE, "static", "landing.html"))


@app.get("/check")
def check():
    return FileResponse(os.path.join(HERE, "static", "check.html"))


@app.get("/api/model-info")
def model_info():
    return METRICS


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")
    try:
        rgb = load_rgb(data)
    except ValueError:
        raise HTTPException(400, "That file is not a readable image. Please upload a JPG or PNG fundus photo.")
    if not looks_like_fundus(rgb):
        raise HTTPException(400, "This doesn't look like a retinal fundus photo (a round, orange-red image of the back of the eye on a black background).")
    crop = crop_fundus(rgb)
    probs, overlay = predict_with_gradcam(model, crop)  # in memory only; nothing is saved
    grade, has_dr, p_dr = decide(probs, METRICS["dr_threshold"])
    return {
        "grade": grade,
        "grade_name": GRADE_NAMES[grade - 1],
        "has_dr": has_dr,
        "dr_probability": round(p_dr, 4),
        "probabilities": [round(float(p), 4) for p in probs],
        "grade_names": GRADE_NAMES,
        "image_png": png_base64(crop),
        "gradcam_png": png_base64(overlay),
    }
