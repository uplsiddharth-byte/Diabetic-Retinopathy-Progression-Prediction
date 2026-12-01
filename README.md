# Diabetic Retinopathy: future severity prediction, and Fovea

Final-year project with two parts:

1. **Research notebooks (`notebooks/`)**: predict a patient's diabetic retinopathy (DR) grade two years ahead from baseline clinical data and fundus photos.
2. **Fovea (`app/`)**: a web prototype that grades an uploaded retinal fundus photo today (DR yes/no, grade 1-5, Grad-CAM heatmap). Live demo: https://fovea-otgc.onrender.com (free tier: the first load after a pause takes about a minute). Run and deploy steps are in [app/README.md](app/README.md).

The two parts use different models and data, so their numbers differ: the notebooks use one baseline photo per patient (562 patients with usable labels), while Fovea trains on every labelled photo of both eyes at both visits (2,313 photos from 629 patients, split by patient into 1,616 train / 354 validation / 343 test photos).

Research prototype, not a medical device. Data: Tianjin Medical University Eye Hospital longitudinal DR dataset (CC BY-NC 4.0, non-commercial use only); the dataset itself is not in this repository.

## Model Performance Comparison

All models were evaluated using the same patient-level test set of 113 patients, selected from a common dataset of 562 patients.

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Clinical Logistic Regression | 55.75% | 40.32% | 34.04% |
| Clinical Random Forest | 70.80% | 38.60% | 40.16% |
| ResNet18 Aligned | 67.26% | 19.49% | 16.26% |
| Combined Model Aligned | 67.26% | 20.56% | 18.57% |
| *Baseline: always predict Grade 1* | *69.03%* | *20.00%* | *16.34%* |
| *Baseline: no change (follow-up = baseline grade)* | *70.80%* | *42.86%* | *40.59%* |

### Key Findings

- Clinical Random Forest achieved the highest accuracy (70.80%) and Macro F1-score (40.16%) of the trained models.
- Logistic Regression achieved the highest balanced accuracy of the trained models (40.32%).
- The no-change baseline performs as well as the best model: the baseline grade is the strongest predictor of the two-year grade.
- ResNet18 predicted Grade 1 for 109 of 113 test patients and struggled to identify minority severity grades. It was trained without class weights.
- Multimodal fusion showed a small improvement over ResNet18 in balanced accuracy and Macro F1, but did not outperform the clinical models.
- Class imbalance remains a major challenge, particularly for Grades 4 and 5.
- Clinical results reproduce exactly; ResNet18 and fusion results vary slightly between runs because the PyTorch seed is not fixed.

See [Diabetic_Retinopathy_Future_Severity_Report.md](Diabetic_Retinopathy_Future_Severity_Report.md) for full details.

### Dataset Split

- Common patients: 562
- Training patients: 449
- Testing patients: 113
- Severity categories: 5

### How to Run

1. Place the dataset at `dataset/retinal-dr-longitudinal/` (containing `Organized_Data of Patients.xlsx`, `corrected_manifest.csv`, and the two fundus image folders).
2. Create an environment and install the dependencies: `pip install -r requirements.txt`.
3. Open the notebooks from the `notebooks/` folder and run them in order:
   - `01_dataset_audit.ipynb`: data checks, binary progression models, then the five-class severity models (retrains all models; ResNet18 training on CPU takes several minutes).
   - `02_explainable_ai.ipynb`: SHAP and Grad-CAM on the saved binary progression models.
   - `03_final_results.ipynb`: displays the final comparison table and confusion matrices.
4. Optional data check: `python src/dataset_inspection.py`.

Paths are relative to the project folder, so the code runs on Windows and macOS.

### Project Limitation

The models are experimental and have not undergone independent external clinical validation. They are not intended for clinical diagnosis.