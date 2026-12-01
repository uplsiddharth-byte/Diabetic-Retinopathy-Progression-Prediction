"""Shared by training and the web app: fundus cropping, preprocessing, model and Grad-CAM."""
import base64
import io

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMG_SIZE = 512
Image.MAX_IMAGE_PIXELS = 25_000_000  # PIL refuses images over 2x this (50 MP) -> 400, instead of decoding ~0.5 GB
GRADE_NAMES = [
    "No apparent retinopathy",
    "Mild non-proliferative DR",
    "Moderate non-proliferative DR",
    "Severe non-proliferative DR",
    "Proliferative DR",
]
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TO_TENSOR = transforms.Compose([transforms.ToTensor(), NORMALIZE])


def crop_fundus(rgb: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Crop the black border around the fundus circle, pad to a square, resize.

    Keeps the aspect ratio (the old pipeline squashed 3:2 photos to 224x224).
    Rows/columns count as fundus only if >5% of their pixels are lit, so burned-in
    corner text does not widen the crop.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lit = gray > 15
    rows = np.flatnonzero(lit.mean(1) > 0.05)
    cols = np.flatnonzero(lit.mean(0) > 0.05)
    if len(rows) and len(cols):
        rgb = rgb[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = rgb.shape[:2]
    side = max(h, w)
    sq = np.zeros((side, side, 3), np.uint8)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = rgb
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)


def looks_like_fundus(rgb: np.ndarray) -> bool:
    """Fundus photos have black corners and an orange-red disc. Calibrated on this dataset
    (corner brightness <= 26, red share >= 0.34); charts and everyday photos fail.
    shortcut: a dark-cornered reddish photo still passes; train a fundus/not-fundus classifier if that matters."""
    h, w = rgb.shape[:2]
    k = max(2, min(h, w) // 16)
    corners = np.concatenate([rgb[:k, :k], rgb[:k, -k:], rgb[-k:, :k], rgb[-k:, -k:]]).mean()
    c = crop_fundus(rgb, 256).astype(float)
    yy, xx = np.mgrid[:256, :256]
    r, g, b = c[np.hypot(yy - 128, xx - 128) < 0.40 * 256].mean(0)
    return corners < 40 and r / (r + g + b + 1e-6) >= 0.36


def enhance(crop: np.ndarray) -> np.ndarray:
    """Ben Graham's preprocessing (Kaggle DR 2015): subtract the local average colour so
    small lesions stand out and camera/lighting differences shrink. The model sees this;
    the user sees the plain crop."""
    size = crop.shape[0]
    out = cv2.addWeighted(crop, 4, cv2.GaussianBlur(crop, (0, 0), size / 30), -4, 128)
    yy, xx = np.mgrid[:size, :size]
    out[(yy - size / 2) ** 2 + (xx - size / 2) ** 2 > (0.47 * size) ** 2] = 128  # hide the rim artefact
    return out


def load_rgb(data: bytes) -> np.ndarray:
    """Decode uploaded bytes to RGB; raises ValueError if it is not an image."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as e:  # PIL raises several types
        raise ValueError("not a readable image") from e
    img = img.convert("RGB")
    img.thumbnail((2048, 2048))  # cap work on huge uploads
    return np.array(img)


def build_model(pretrained: bool = False) -> nn.Module:
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, len(GRADE_NAMES))
    return m


def predict_with_gradcam(model: nn.Module, crop: np.ndarray):
    """Return (probabilities[5], overlay RGB) for one cropped (not enhanced) fundus image.

    Grad-CAM: same maths as notebooks/02_explainable_ai.ipynb (layer4[-1], mean
    gradients as channel weights, ReLU, jet colour map, 0.6/0.4 blend).
    """
    x = TO_TENSOR(Image.fromarray(enhance(crop))).unsqueeze(0)
    # Grad-CAM only needs gradients at layer4's output, so run the convolutions without a
    # graph and track gradients from there on. Same numbers, ~100 MB less memory (fits a 512 MB host).
    with torch.no_grad():
        f = model.layer4(model.layer3(model.layer2(model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(x))))))))
    f.requires_grad_(True)
    logits = model.fc(torch.flatten(model.avgpool(f), 1))
    probs = torch.softmax(logits, 1)[0]
    logits[0, int(probs.argmax())].backward()
    cam = torch.relu((f.grad.mean((2, 3), keepdim=True) * f).sum(1)).squeeze().detach().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    heat = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, crop.shape[1::-1])), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(crop, 0.6, cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), 0.4, 0)
    return probs.detach().numpy(), overlay


def decide(probs: np.ndarray, dr_threshold: float):
    """DR yes/no from P(grade 2-5) vs a threshold tuned on validation data; the grade is
    then the most likely grade on the matching side, so verdict and grade never disagree."""
    p_dr = float(probs[1:].sum())
    has_dr = p_dr >= dr_threshold
    grade = int(np.argmax(probs[1:])) + 2 if has_dr else 1
    return grade, has_dr, p_dr


def png_base64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
