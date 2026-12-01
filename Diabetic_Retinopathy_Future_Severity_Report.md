# Diabetic Retinopathy – Future Severity Prediction

## 1. Introduction

Diabetic Retinopathy (DR) is an eye condition associated with diabetes that can lead to vision impairment if it progresses without timely detection and management.

This project focuses on predicting a patient's future diabetic retinopathy severity grade using baseline clinical information and retinal fundus images, with the recorded severity grade at the two-year follow-up as the prediction target.

Unlike binary classification approaches that predict only whether progression occurs, this project explores five-class severity prediction, covering Grades 1 to 5.

The project began with a binary task (will DR progress within two years: yes or no). Those models ranked patients close to chance level (ROC-AUC between 0.42 and 0.56), so the problem was reframed as five-class severity prediction, which is also more informative clinically.

## 2. Project Objectives

- Predict future diabetic retinopathy severity grades from 1 to 5.
- Analyze baseline clinical information using machine learning algorithms.
- Extract retinal image features using a pretrained ResNet18 convolutional neural network.
- Explore multimodal prediction by combining clinical and image model outputs.
- Compare model performance using accuracy, balanced accuracy, Macro F1-score, and confusion matrices.
- Investigate the challenges of predicting underrepresented severity grades.

## 3. Dataset Description

The project uses longitudinal diabetic retinopathy patient data containing baseline clinical records, retinal fundus images, and two-year follow-up information.

### 3.1 Dataset Summary

- 563 patients had valid baseline and follow-up severity grades.
- 562 patients had usable matched baseline retinal images.
- A corrected image manifest was used to associate baseline and follow-up images with their corresponding patient IDs. It pairs each baseline image with the follow-up image of the same eye using image registration (SIFT/ECC).
- One highest-quality baseline image was selected per patient for the image classification experiment. This image is not always of the worse eye, whose grade is the target.
- Grades 6 (after laser treatment) and 7 (missing) were excluded from the target.
- The HIS-DM column was removed because about 70% of its values were missing.
- As a data-quality check, the dataset's recorded progression label agreed with the observed change in grade for 99.82% of patients.
- The final experiments used 562 common patients with both clinical information and usable baseline images.

### 3.2 Severity Grade Distribution

The final common dataset contained the following distribution:

| Grade | Description | Patients |
|---|---|---:|
| 1 | No Apparent Retinopathy | 389 |
| 2 | Mild NPDR | 81 |
| 3 | Moderate NPDR | 74 |
| 4 | Severe NPDR | 12 |
| 5 | Proliferative DR | 6 |
| **Total** | | **562** |

Across all 563 patients with valid grades the distribution is 390 / 81 / 74 / 12 / 6; the one additional patient is Grade 1 and had no usable image.

The dataset is highly imbalanced, with Grade 1 representing the majority of patients (69%) and Grades 4 and 5 having considerably fewer samples. Only 3 Grade 4 patients and 1 Grade 5 patient fall in the test set.

## 4. Methodology

### 4.1 Target Variable

The prediction target was the recorded two-year follow-up severity grade, represented by five classes:

1. Grade 1 – No Apparent Retinopathy
2. Grade 2 – Mild NPDR
3. Grade 3 – Moderate NPDR
4. Grade 4 – Severe NPDR
5. Grade 5 – Proliferative DR

Baseline clinical information and baseline retinal images were used as model inputs. The follow-up severity grade was used as the target.

### 4.2 Patient Matching and Data Splitting

Clinical and image datasets were matched using patient IDs.

Initially, the clinical and image experiments used independently generated train-test splits. During validation, patient-level comparisons revealed that these splits did not contain the same patients: the clinical and image test sets shared only 63 of 113 patients, so fusing their predictions would have combined outputs for different people. Results from those earlier, unaligned runs are therefore not used.

To ensure a fair multimodal comparison, the datasets were aligned using their common patient IDs.

The final dataset contained 562 patients and was divided using a shared stratified 80:20 patient-level split:

- Training set: 449 patients
- Testing set: 113 patients

The same patient IDs were used for both clinical and image model training and testing. This ensured that the clinical and image probability outputs corresponded to the same patients during multimodal fusion.

### 4.3 Clinical Machine Learning

Baseline clinical information was used to predict future severity grades.

Two machine learning algorithms were implemented:

- Logistic Regression
- Random Forest

The preprocessing pipeline was built with scikit-learn's ColumnTransformer and fitted on the training set only:

- Median imputation for missing values.
- Standard scaling of features.

Columns were routed by data type: numerical columns to imputation and scaling, and non-numerical columns to most-frequent imputation and one-hot encoding. In the source data every column, including the coded ones (DR grades, sex, and yes/no medical history), is stored as a number, so all features passed through the numerical branch and no one-hot encoding was applied in the final experiment. Coded variables were therefore treated as numbers; this is reasonable for the ordinal DR grades, but nominal codes would be better one-hot encoded in future work.

The baseline DR grades of each eye and of the worse eye were included as input features.

Model settings:

- Logistic Regression: balanced class weights, max_iter = 3000.
- Random Forest: 300 trees, min_samples_leaf = 2, balanced class weights.

Balanced class weighting was used in both clinical classifiers to account for the imbalanced severity distribution.

Both models were trained using the shared training set of 449 patients and evaluated on the same 113 test patients.

### 4.4 Retinal Image Classification

ResNet18, a pretrained convolutional neural network, was used for retinal fundus image classification.

The image processing and training workflow included:

- Resizing retinal images to 224 × 224 pixels (the original 2992 × 2000 photographs are reduced about 13-fold and their aspect ratio is not preserved).
- Random horizontal flipping of training images as data augmentation.
- Applying ImageNet normalization.
- Using pretrained ResNet18 weights.
- Replacing the original final classification layer with a five-class output layer.
- Initially freezing the feature extraction layers and training the final classification layer.
- Fine-tuning the final ResNet18 block (layer4) and classification layer.

The model was trained in two stages:

1. Initial training of the new output layer for 10 epochs (Adam, learning rate 0.001).
2. Fine-tuning of layer4 and the output layer for 5 additional epochs (Adam, learning rates 0.0001 and 0.0005).

A batch size of 16 was used, and training ran on CPU.

The final image model was trained using the 449 shared training patients and evaluated using the same 113 test patients as the clinical models.

CrossEntropyLoss was used as the training loss function. In the final aligned run it was used without class weights, unlike the balanced class weighting used for the clinical models. No validation set or early stopping was used.

### 4.5 Multimodal Prediction

A late-fusion approach was implemented by combining the probability outputs of the Clinical Random Forest and the aligned ResNet18 model.

Both models generated five-class probability distributions corresponding to Grades 1–5.

The probability outputs were averaged with equal weights to obtain the final combined prediction.

Since both models were trained and evaluated using the same patient-level split, their predictions were aligned patient by patient.

### 4.6 Model Evaluation

The models were evaluated using:

- Accuracy
- Balanced Accuracy
- Macro F1-score
- Classification Report
- Confusion Matrix

Accuracy measures the overall proportion of correct predictions.

Balanced Accuracy considers the recall of each severity class, while Macro F1 calculates the average F1-score across all five classes, giving equal importance to each grade.

These additional metrics are particularly important because the dataset contains a significant class imbalance.

To put the results in context, two simple baselines were evaluated on the same 113 test patients:

- **Always predict Grade 1:** assigns every patient the majority grade.
- **No change:** predicts that each patient's follow-up grade equals their baseline grade (worse eye).

## 5. Experimental Results and Analysis

### 5.1 Final Model Performance Comparison

All four models were evaluated using the same held-out test set of 113 patients.

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Clinical Logistic Regression | 55.75% | 40.32% | 34.04% |
| Clinical Random Forest | 70.80% | 38.60% | 40.16% |
| ResNet18 Aligned | 67.26% | 19.49% | 16.26% |
| Combined Model Aligned | 67.26% | 20.56% | 18.57% |
| *Baseline: always predict Grade 1* | *69.03%* | *20.00%* | *16.34%* |
| *Baseline: no change (follow-up = baseline grade)* | *70.80%* | *42.86%* | *40.59%* |

The two baselines are discussed in Section 5.7.

### 5.2 Clinical Model Results

The Clinical Random Forest achieved the highest overall accuracy and Macro F1-score among the four approaches.

**Clinical Random Forest:**

- Accuracy: 70.80%
- Balanced Accuracy: 38.60%
- Macro F1-score: 40.16%

**Clinical Logistic Regression:**

- Accuracy: 55.75%
- Balanced Accuracy: 40.32%
- Macro F1-score: 34.04%

Random Forest performed better in overall accuracy and Macro F1-score, while Logistic Regression achieved slightly higher balanced accuracy.

The Clinical Random Forest was therefore selected as the strongest overall model based on its combined performance across the reported metrics.

### 5.3 Image Model Results

The aligned ResNet18 model achieved:

- Accuracy: 67.26%
- Balanced Accuracy: 19.49%
- Macro F1-score: 16.26%

The confusion matrix showed that the model correctly identified 76 out of 78 Grade 1 patients.

However, it struggled to identify the minority severity grades. Most Grade 2, Grade 3, Grade 4, and Grade 5 cases were incorrectly classified as Grade 1.

This indicates that the model achieved relatively high overall accuracy but had limited ability to distinguish all five severity categories. In practice it learned to predict the majority class: it assigned Grade 1 to 109 of the 113 test patients, and its accuracy is below that of always predicting Grade 1 (69.03%).

Likely causes include training without class weights, the small training set (449 images), the loss of fine lesion detail when photographs are reduced to 224 × 224 pixels, and the absence of a validation set for early stopping.

The ResNet18 results are also not exactly reproducible, because PyTorch's random seed was not fixed. A full re-run of the notebook gave 63.72% accuracy, 19.54% balanced accuracy and 17.66% Macro F1 for ResNet18, and 67.26% / 22.72% / 21.04% for the combined model. The clinical model results reproduced exactly.

### 5.4 Multimodal Model Results

The aligned combined model achieved:

- Accuracy: 67.26%
- Balanced Accuracy: 20.56%
- Macro F1-score: 18.57%

The multimodal model showed a small improvement over ResNet18 alone in balanced accuracy and Macro F1-score.

However, it did not outperform Clinical Random Forest in any of the three reported metrics.

Therefore, the equal-weight probability fusion approach did not demonstrate an overall performance improvement over the strongest clinical model.

### 5.5 Confusion Matrix Analysis

The confusion matrices provided additional insight into the classification performance of the four models.

**Clinical Logistic Regression:**
- Correctly identified 50 Grade 1 patients.
- Correctly identified 6 Grade 2 patients.
- Correctly identified 5 Grade 3 patients.
- Correctly identified 2 Grade 4 patients.
- Did not correctly identify the single Grade 5 patient.

**Clinical Random Forest:**
- Correctly identified 68 Grade 1 patients.
- Correctly identified 2 Grade 2 patients.
- Correctly identified 9 Grade 3 patients.
- Correctly identified 1 Grade 4 patient.
- Did not correctly identify the single Grade 5 patient.

**ResNet18 Aligned:**
- Correctly identified 76 Grade 1 patients.
- Did not correctly identify any patients in Grades 2–5.

**Combined Model Aligned:**
- Correctly identified 75 Grade 1 patients.
- Correctly identified 1 Grade 3 patient.
- Did not correctly identify patients in Grades 2, 4, or 5.

These findings demonstrate that the clinical models provided better differentiation among severity categories than the image and combined models in this experiment.

### 5.6 Overall Observation

Clinical Random Forest was the strongest overall approach, achieving 70.80% accuracy and 40.16% Macro F1-score.

Logistic Regression achieved the highest balanced accuracy at 40.32%.

The image model achieved 67.26% accuracy but struggled with minority severity grades. Multimodal fusion provided only a small improvement over ResNet18 alone and did not outperform the clinical models.

The results highlight the importance of evaluating imbalanced classification problems using multiple performance metrics rather than relying on accuracy alone.

### 5.7 Comparison with Simple Baselines

Always predicting Grade 1 reaches 69.03% accuracy but only 20.00% balanced accuracy and 16.34% Macro F1. This shows why accuracy alone is misleading on this dataset: ResNet18 and the combined model have similar accuracy to this baseline and similar balanced accuracy.

The no-change baseline, which predicts that the follow-up grade equals the baseline grade, reaches 70.80% accuracy, 42.86% balanced accuracy and 40.59% Macro F1. Across all 563 patients, 71.4% kept the same grade over two years.

The Clinical Random Forest matches this baseline on accuracy and is slightly below it on balanced accuracy and Macro F1. Diabetic retinopathy usually changes slowly over two years, so the baseline grade is the strongest single predictor. The models learned this signal but have not yet shown value beyond it. Predicting the change from the baseline grade is therefore a key direction for future work.

### 5.8 Explainability

Two explainability methods were demonstrated during the binary progression phase of the project:

- **SHAP** (TreeExplainer and LinearExplainer) on the binary Random Forest and Logistic Regression models. For the Random Forest, the highest-ranked features were NEUT1, LYMPH1 and glucose (GLU), followed by NEUT, total bilirubin (TBIL), HbA1c, platelets (PLT) and LYMPH. The two models' rankings differed considerably.
- **Grad-CAM** on the binary ResNet18 model, applied to the final convolutional block (layer4) to highlight the image regions that most influenced a prediction.

These analyses explain the binary progression models, whose ROC-AUC was close to chance level. They demonstrate the explainability pipeline rather than establishing risk factors, and they have not yet been applied to the final severity models. The SHAP values were computed on a sample of patients that included training patients.

## 6. Limitations

The project has several limitations:

1. **Class imbalance:** Grade 1 accounts for most of the dataset, while Grades 4 and 5 have very few samples.
2. **Limited minority-class performance:** The models struggled to identify Grades 2, 4, and 5 consistently.
3. **Dataset size:** The final multimodal experiment used 562 patients, with 449 for training and 113 for testing.
4. **Limited validation:** Results are based on a single stratified patient-level train-test split and require further independent validation.
5. **Image-model performance:** ResNet18 achieved relatively high accuracy but showed poor balanced accuracy and Macro F1 due to its difficulty identifying minority grades.
6. **Multimodal fusion:** Equal-weight probability averaging did not improve performance over Clinical Random Forest.
7. **Generalization:** The results have not been validated on an independent external dataset.
8. **No-change baseline:** The best model matches, but does not exceed, the simple prediction that a patient's grade will not change.
9. **Image-model training:** The final ResNet18 was trained without class weights, on images reduced to 224 × 224 pixels, and using one image per patient that is not always of the worse eye.
10. **Reproducibility:** The ResNet18 and combined-model results vary between runs because the PyTorch random seed was not fixed.
11. **Explainability scope:** SHAP and Grad-CAM were applied to the binary progression models, not to the final severity models.
12. **Feature encoding:** Coded categorical variables were treated as numbers rather than one-hot encoded.

## 7. Future Scope

The project can be improved through:

- Collecting a larger and more balanced retinal image dataset.
- Exploring data augmentation and class-imbalance handling techniques.
- Evaluating ordinal classification methods that account for the ordered nature of severity grades.
- Predicting the change from the baseline grade, so that models are judged against the no-change baseline.
- Experimenting with more advanced retinal image architectures, higher input resolution, contrast enhancement (such as CLAHE), and class-weighted or focal loss.
- Using both eyes, or the worse eye, for each patient.
- Applying grouped, stratified cross-validation and independent external validation.
- Fixing random seeds so that image-model results are reproducible.
- Exploring improved multimodal fusion strategies, such as tuned weights or stacking.
- Applying SHAP and Grad-CAM to the final severity models, using test patients only.
- One-hot encoding nominal clinical variables.
- Evaluating model performance separately for each severity grade using additional validation data.

## 8. Conclusion

This project explored the prediction of future diabetic retinopathy severity using baseline clinical information and retinal fundus images.

Clinical Logistic Regression, Clinical Random Forest, ResNet18, and a multimodal probability-fusion approach were implemented and evaluated using a shared patient-level training and testing split.

The Clinical Random Forest achieved the strongest overall performance, with 70.80% accuracy, 38.60% balanced accuracy, and 40.16% Macro F1-score.

Logistic Regression achieved the highest balanced accuracy of 40.32%. The aligned ResNet18 model achieved 67.26% accuracy, while the combined model achieved 67.26% accuracy and showed only a small improvement over ResNet18 in balanced accuracy and Macro F1-score.

A simple no-change baseline (predicting that the follow-up grade equals the baseline grade) performed as well as the best model. The baseline grade is the strongest predictor of future severity, and showing improvement beyond it is the main goal for further work.

Although the results demonstrate the potential of machine learning and deep learning for exploring future diabetic retinopathy severity prediction, the models continue to struggle with underrepresented severity grades.

Further research using larger, more balanced datasets, improved classification techniques, and independent validation is necessary before considering clinical applications.

The developed system is an experimental research prototype and is not intended for clinical diagnosis.
