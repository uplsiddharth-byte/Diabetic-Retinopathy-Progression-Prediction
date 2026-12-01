"""Run from the project root:  pytest app/test_app.py"""
import io
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.model_utils import decide

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
client = TestClient(app)


def held_out_image():
    """A real test-split photo if the dataset is present, else a synthetic dark-bordered disc."""
    csv = os.path.join(ROOT, "app", "model", "test_images.csv")
    if os.path.exists(csv):
        path = os.path.join(ROOT, pd.read_csv(csv).src.iloc[0])
        if os.path.exists(path):
            return open(path, "rb").read()
    yy, xx = np.mgrid[:400, :600]
    img = np.zeros((400, 600, 3), np.uint8)
    img[(yy - 200) ** 2 + (xx - 300) ** 2 < 180 ** 2] = (180, 90, 40)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG")
    return buf.getvalue()


def test_predict_returns_consistent_result():
    r = client.post("/api/predict", files={"file": ("eye.jpg", held_out_image(), "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert 1 <= d["grade"] <= 5
    assert len(d["probabilities"]) == 5
    assert sum(d["probabilities"]) == pytest.approx(1, abs=1e-3)
    assert d["has_dr"] == (d["grade"] > 1)
    assert d["gradcam_png"] and d["image_png"]


def test_rejects_non_image():
    r = client.post("/api/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_rejects_non_fundus():
    buf = io.BytesIO()
    Image.new("RGB", (600, 400), (220, 220, 220)).save(buf, format="JPEG")
    r = client.post("/api/predict", files={"file": ("chart.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 400


def test_decide_verdict_and_grade_agree():
    assert decide(np.array([.6, .3, .05, .03, .02]), 0.44)[:2] == (1, False)
    assert decide(np.array([.5, .4, .05, .03, .02]), 0.44)[:2] == (2, True)
    assert decide(np.array([.3, .1, .1, .1, .4]), 0.44)[:2] == (5, True)


def test_page_and_model_info():
    assert client.get("/").status_code == 200
    assert client.get("/check").status_code == 200
    assert "test" in client.get("/api/model-info").json()
