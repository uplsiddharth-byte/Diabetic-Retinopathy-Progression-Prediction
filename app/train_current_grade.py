"""Train a ResNet18 that grades the DR visible in a fundus photo *now* (grades 1-5).

Run from the project root:  python app/train_current_grade.py
Writes app/model/current_grade_resnet18.pth, metrics.json and test_images.csv.

Labels: the Excel file grades each eye (OS = left, OD = right) at baseline and at
follow-up, but the photos do not say which eye they show. Most follow-up photos have
"R"/"L" burned into the corner; we read that, train a small left/right classifier on
those photos, and use it to label the rest. Unsure photos are dropped.
"""
import argparse
import glob
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GroupKFold, cross_val_score, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_utils import IMG_SIZE, NORMALIZE, TO_TENSOR, build_model, crop_fundus, decide, enhance  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset", "retinal-dr-longitudinal")
APP = os.path.join(ROOT, "app")
CACHE = os.path.join(APP, "cache", str(IMG_SIZE))
OUT = os.path.join(APP, "model")
SEED = 42


# ---------- 1. images, cached crops, burned-in R/L ----------
def read_side_text(gray: np.ndarray):
    """'R'/'L' from the corner text of follow-up photos, None if absent.

    The glyph's top-right quarter is lit for R (its bowl) and empty for L;
    on this dataset the two values cluster at ~0.22 and ~0.12.
    """
    h, w = gray.shape
    c = gray[-h // 10:-h // 20, -w // 8:] > 128
    if c.sum() < 20:
        return None
    ys, xs = np.nonzero(c)
    g = c[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return "R" if g[:g.shape[0] // 2, g.shape[1] // 2:].mean() > 0.17 else "L"


def cache_one(item):
    src, dst = item
    bgr = cv2.imread(src)
    side = read_side_text(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    if not os.path.exists(dst):
        cv2.imwrite(dst, cv2.cvtColor(crop_fundus(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    return side


def index_images():
    rows = []
    for p in sorted(glob.glob(os.path.join(DATA, "baseline fundus images", "*", "*.jpg"))):
        rows.append(dict(src=p, pid=int(os.path.basename(os.path.dirname(p))), time="baseline"))
    for p in sorted(glob.glob(os.path.join(DATA, "2 year follow-up fundus images", "*.jpg"))):
        rows.append(dict(src=p, pid=int(os.path.basename(p).split("_")[0]), time="followup"))
    df = pd.DataFrame(rows)
    df["crop"] = [os.path.join(CACHE, f"{t}_{os.path.splitext(os.path.basename(s))[0]}.jpg")
                  for t, s in zip(df.time, df.src)]
    os.makedirs(CACHE, exist_ok=True)
    with ProcessPoolExecutor() as ex:
        df["text_side"] = list(ex.map(cache_one, zip(df.src, df.crop), chunksize=8))
    return df


# ---------- 2. left/right classifier for photos without text ----------
@torch.no_grad()
def embed_halves(paths, device):
    """ImageNet ResNet18 feature maps averaged separately over the left and right half.

    Pooling the whole image would discard *where* the optic disc is, which is the cue.
    """
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    body = nn.Sequential(*list(net.children())[:-2]).eval().to(device)
    out = []
    for i in range(0, len(paths), 64):
        x = torch.stack([TO_TENSOR(Image.open(p).convert("RGB")) for p in paths[i:i + 64]]).to(device)
        fm = body(x)
        w = fm.shape[3] // 2
        out.append(torch.cat([fm[..., :w].mean((2, 3)), fm[..., w:].mean((2, 3))], 1).cpu())
    return torch.cat(out).numpy()


def assign_sides(df, device):
    f = embed_halves(df.crop.tolist(), device)
    ff = np.hstack([f[:, 512:], f[:, :512]])  # a mirrored image swaps the halves
    lab = df.text_side.notna().to_numpy()
    y = (df.text_side[lab] == "R").astype(int).to_numpy()
    # a mirrored left eye looks like a right eye: mirroring doubles the training data
    X = np.vstack([f[lab], ff[lab]])
    Y = np.concatenate([y, 1 - y])
    groups = np.concatenate([df.pid[lab], df.pid[lab]])
    clf = LogisticRegression(max_iter=5000, C=0.5)
    cv_acc = cross_val_score(clf, X, Y, groups=groups, cv=GroupKFold(5)).mean()
    clf.fit(X, Y)
    p_right = clf.predict_proba(f)[:, 1]
    df["p_right"] = p_right
    side = np.where(p_right > 0.85, "R", np.where(p_right < 0.15, "L", None))
    df["side"] = np.where(lab, df.text_side, side)
    # two photos from one visit should be the two different eyes; if not, drop the guessed ones
    for _, g in df[df.text_side.isna()].groupby(["pid", "time"]):
        full = df[(df.pid == g.pid.iloc[0]) & (df.time == g.time.iloc[0])]
        if len(full) == 2 and full.side.nunique() == 1:
            df.loc[g.index, "side"] = None
    # sanity check without labels: same-visit pairs should come out as opposite eyes
    pairs = [g.p_right.to_numpy() for _, g in df[~lab].groupby(["pid", "time"]) if len(g) == 2]
    opposite = sum((a > 0.5) != (b > 0.5) for a, b in pairs)
    return df, dict(text_labelled=int(lab.sum()), cv_accuracy=round(float(cv_acc), 4),
                    unlabelled_pairs_opposite=f"{opposite}/{len(pairs)}",
                    classifier_labelled=int((~lab & df.side.notna()).sum()),
                    dropped_unsure=int(df.side.isna().sum()))


# ---------- 3. grades per eye ----------
def attach_grades(df):
    xl = os.path.join(DATA, "Organized_Data of Patients.xlsx")
    for time, sheet in (("baseline", "Baseline"), ("followup", "2 year follow-up")):
        s = pd.read_excel(xl, sheet_name=sheet)
        os_col = next(c for c in s.columns if c.startswith("OS Grade"))
        od_col = next(c for c in s.columns if c.startswith("OD Grade"))
        m = s.set_index(s.ID.astype(int))
        sel = df.time == time
        df.loc[sel & (df.side == "L"), "grade"] = df.loc[sel & (df.side == "L"), "pid"].map(m[os_col])
        df.loc[sel & (df.side == "R"), "grade"] = df.loc[sel & (df.side == "R"), "pid"].map(m[od_col])
    df = df[df.grade.isin([1, 2, 3, 4, 5])].copy()  # 6 = after laser, 7 = missing
    df["grade"] = df.grade.astype(int)
    return df


# ---------- 4. training ----------
class Fundus(Dataset):
    def __init__(self, df, tf):
        self.paths, self.y, self.tf = df.crop.tolist(), (df.grade - 1).tolist(), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        crop = np.array(Image.open(self.paths[i]).convert("RGB"))
        return self.tf(Image.fromarray(enhance(crop))), self.y[i]


TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2, 0.2, 0.1),
    transforms.ToTensor(), NORMALIZE,
])


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.softmax(model(x.to(device)), 1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def run_epochs(model, params, epochs, lr, train_dl, val_dl, crit, device, best):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y in train_dl:
            opt.zero_grad()
            loss = crit(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        sched.step()
        yv, pv = predict(model, val_dl, device)
        # weighted kappa respects grade order and is steadier than macro F1 with tiny classes
        kappa = cohen_kappa_score(yv, pv.argmax(1), weights="quadratic")
        print(f"  epoch {ep + 1}/{epochs}  loss {tot / len(train_dl.dataset):.3f}  val kappa {kappa:.3f}", flush=True)
        if kappa > best["kappa"]:
            best.update(kappa=kappa, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})


def tune_threshold(y, p):
    """P(DR) cut-off that maximises sensitivity + specificity (Youden's J) on validation."""
    p_dr, dr = p[:, 1:].sum(1), y > 0
    cands = np.unique(np.round(p_dr, 3))
    j = [(p_dr[dr] >= t).mean() + (p_dr[~dr] < t).mean() for t in cands]
    return float(cands[int(np.argmax(j))])


def metrics(y, p, thr):
    pred = np.array([decide(q, thr)[0] for q in p]) - 1
    dr_true, dr_pred = y > 0, pred > 0
    tp = int((dr_true & dr_pred).sum()); fn = int((dr_true & ~dr_pred).sum())
    tn = int((~dr_true & ~dr_pred).sum()); fp = int((~dr_true & dr_pred).sum())
    return dict(
        n=int(len(y)),
        accuracy=round(accuracy_score(y, pred), 4),
        balanced_accuracy=round(balanced_accuracy_score(y, pred), 4),
        macro_f1=round(f1_score(y, pred, average="macro"), 4),
        quadratic_kappa=round(cohen_kappa_score(y, pred, weights="quadratic"), 4),
        dr_sensitivity=round(tp / max(tp + fn, 1), 4),
        dr_specificity=round(tn / max(tn + fp, 1), 4),
        confusion_matrix=confusion_matrix(y, pred, labels=range(5)).tolist(),
        per_grade_count=np.bincount(y, minlength=5).tolist(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    print("1/4 indexing and cropping images (first run takes a minute)...", flush=True)
    df = index_images()
    print("2/4 working out left/right eye...", flush=True)
    df, lat = assign_sides(df, device)
    print("   ", lat)
    df = attach_grades(df)
    print("    labelled images:", len(df), "grades:", df.grade.value_counts().sort_index().to_dict())

    # split by patient so no patient's eyes or visits appear in two splits
    pmax = df.groupby("pid").grade.max()
    tr_p, rest = train_test_split(pmax.index, test_size=0.30, random_state=SEED, stratify=pmax)
    va_p, te_p = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=pmax[rest])
    tr, va, te = (df[df.pid.isin(s)] for s in (tr_p, va_p, te_p))
    print(f"    split images train {len(tr)} / val {len(va)} / test {len(te)}")

    mk = lambda d, tf, sh: DataLoader(Fundus(d, tf), batch_size=32, shuffle=sh, num_workers=4, persistent_workers=True)
    train_dl, val_dl, test_dl = mk(tr, TRAIN_TF, True), mk(va, TO_TENSOR, False), mk(te, TO_TENSOR, False)

    # sqrt of balanced weights: rare grades count more without the tiny Grade 4/5 classes dominating
    w = compute_class_weight("balanced", classes=np.arange(5), y=tr.grade - 1)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(np.sqrt(w), dtype=torch.float32).to(device))

    model = build_model(pretrained=True).to(device)
    best = {"kappa": -1.0, "state": None}
    print("3/4 stage 1: new output layer only", flush=True)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    run_epochs(model, model.fc.parameters(), 3, 1e-3, train_dl, val_dl, crit, device, best)
    print("    stage 2: fine-tune layer3, layer4 and output", flush=True)
    for mod in (model.layer3, model.layer4):
        for p in mod.parameters():
            p.requires_grad = True
    params = [p for p in model.parameters() if p.requires_grad]
    run_epochs(model, params, args.epochs, 1e-4, train_dl, val_dl, crit, device, best)

    print("4/4 testing the best epoch on held-out patients", flush=True)
    model.load_state_dict(best["state"])
    thr = tune_threshold(*predict(model, val_dl, device))
    print("    DR threshold tuned on validation:", thr)
    yt, pt = predict(model, test_dl, device)
    m = metrics(yt, pt, thr)
    print("   ", {k: v for k, v in m.items() if k != "confusion_matrix"})
    print("    confusion matrix (rows = true grade 1-5):", *m["confusion_matrix"], sep="\n    ")

    os.makedirs(OUT, exist_ok=True)
    torch.save(model.cpu().state_dict(), os.path.join(OUT, "current_grade_resnet18.pth"))
    te.assign(pred=[decide(q, thr)[0] for q in pt], src=[os.path.relpath(s, ROOT) for s in te.src])[
        ["src", "pid", "time", "side", "grade", "pred"]].to_csv(os.path.join(OUT, "test_images.csv"), index=False)
    json.dump(dict(trained=str(date.today()), image_size=IMG_SIZE, best_val_kappa=round(best["kappa"], 4), dr_threshold=thr,
                   split=dict(train=len(tr), val=len(va), test=len(te),
                              patients=dict(train=len(tr_p), val=len(va_p), test=len(te_p))),
                   laterality=lat, test=m),
              open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    print("saved to", OUT)


if __name__ == "__main__":
    main()
