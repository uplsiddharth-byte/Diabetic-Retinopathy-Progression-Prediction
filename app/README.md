# Fovea: DR screening prototype

Upload a retinal fundus photo. The app says whether it shows diabetic retinopathy (DR), estimates the grade (1–5), and shows a Grad-CAM heatmap of where the model looked.

This is a research prototype, not a medical device.

## How it differs from the main project

The notebooks predict the grade a patient will have **in two years**. This app grades what the photo shows **now**. It uses a separate ResNet18 trained by `train_current_grade.py`:

- **Labels:** each photo is labelled with its own eye's grade (OS = left, OD = right), from both the baseline and the follow-up visits. Grades 6 and 7 are excluded.
- **Which eye each photo shows:**
  - Most follow-up photos have "R" or "L" printed in the corner, so the script reads it.
  - For the other photos, a left/right classifier trained on those printed labels guesses the eye.
  - Photos it is unsure about are dropped.
- **Split:** by patient, 70/15/15 for train/validation/test. No patient appears in two splits.
- **Images:** the black border is cropped off and the photo is padded to a square at 512 px, so the aspect ratio is kept. The model sees a contrast-enhanced copy (Ben Graham's method: subtract the local average colour so small lesions stand out); users see the plain photo.
- **Training:** class-weighted loss, augmentation, and the best epoch is chosen by validation weighted (quadratic) kappa. The DR yes/no cut-off is then tuned on the validation set (Youden's J, about 0.44) and stored in `metrics.json`.
- **Outputs:** test metrics go to `model/metrics.json`, and the test photos with predictions go to `model/test_images.csv`.

## Run locally (from the project root)

```bash
pip install -r app/requirements.txt
python app/train_current_grade.py   # needs dataset/retinal-dr-longitudinal; about 10 min on Apple GPU
uvicorn app.main:app --reload       # open http://127.0.0.1:8000
pytest app/test_app.py
```

To try it, upload photos listed in `app/model/test_images.csv`. The model never saw these during training.

## Deploy to Render (free)

1. Push the repo to GitHub (the `.pth` weights are tracked, 45 MB).
2. On render.com: **New > Blueprint**, connect the repo, and apply. `render.yaml` at the repo root does the rest.
3. The free plan has 512 MB RAM and sleeps when idle (the first visit after a pause takes about a minute).

## Deploy to Hugging Face Spaces (Docker)

Docker Spaces on the free CPU tier now need a Hugging Face PRO subscription (HTTP 402 otherwise).


1. Create a Space with the **Docker** SDK.
2. Copy `app/` into it (keeping the `app/` folder) and move `app/Dockerfile` to the Space root. Then change the `COPY` lines' source paths if needed.
3. Add this header to the Space's README:
   ```
   ---
   title: Fovea
   sdk: docker
   app_port: 7860
   ---
   ```
4. Upload `app/model/current_grade_resnet18.pth` (about 45 MB) with Git LFS or the web uploader.

Data: Tianjin Medical University Eye Hospital longitudinal DR dataset, CC BY-NC 4.0 (non-commercial use only).
