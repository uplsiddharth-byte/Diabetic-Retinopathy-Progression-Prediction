
import pandas as pd
import os

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset", "retinal-dr-longitudinal")

excel_path = os.path.join(
    BASE, "Organized_Data of Patients.xlsx"
)

manifest_path = os.path.join(
    BASE, "corrected_manifest.csv"
)

# Load workbook
baseline = pd.read_excel(
    excel_path, sheet_name="Baseline"
)

followup = pd.read_excel(
    excel_path, sheet_name="2 year follow-up"
)

manifest = pd.read_csv(manifest_path)

# 1. Baseline columns
print("\n========== BASELINE COLUMNS ==========")

for col in baseline.columns:
    print(
        col,
        "| Type:", baseline[col].dtype,
        "| Missing:", baseline[col].isna().sum()
    )

# 2. Follow-up columns
print("\n========== FOLLOW-UP COLUMNS ==========")

for col in followup.columns:
    print(
        col,
        "| Type:", followup[col].dtype,
        "| Missing:", followup[col].isna().sum()
    )

# 3. Progression distribution
print("\n========== PROGRESSION DISTRIBUTION ==========")

progression_col = "Progression (1=No; 2=Yes)"

print(followup[progression_col].value_counts(dropna=False))

# 4. Patient ID matching
print("\n========== PATIENT MATCHING ==========")

baseline_ids = set(baseline["ID"].dropna())
followup_ids = set(followup["ID"].dropna())
manifest_ids = set(manifest["patient_id"].dropna())

print("Baseline unique IDs:", len(baseline_ids))
print("Follow-up unique IDs:", len(followup_ids))
print("Manifest unique IDs:", len(manifest_ids))

print("Baseline without follow-up:",
      len(baseline_ids - followup_ids))

print("Follow-up without baseline:",
      len(followup_ids - baseline_ids))

# 5. Image quality
print("\n========== IMAGE QUALITY ==========")

print(manifest["quality"].describe())

print("Missing quality values:",
      manifest["quality"].isna().sum())

print("Method distribution:")
print(manifest["method"].value_counts(dropna=False))

# 6. Check whether manifest image paths exist
print("\n========== IMAGE PATH VALIDATION ==========")

baseline_exists = manifest["baseline_path"].apply(
    lambda p: os.path.isfile(os.path.join(BASE, p))
)

followup_exists = manifest["followup_path"].apply(
    lambda p: os.path.isfile(os.path.join(BASE, p))
)

print("Existing baseline images:", baseline_exists.sum())
print("Missing baseline images:", (~baseline_exists).sum())

print("Existing follow-up images:", followup_exists.sum())
print("Missing follow-up images:", (~followup_exists).sum())

# 7. Duplicate checks
print("\n========== DUPLICATE CHECKS ==========")

print("Duplicate baseline IDs:",
      baseline["ID"].duplicated().sum())

print("Duplicate follow-up IDs:",
      followup["ID"].duplicated().sum())

print("Duplicate manifest keys:",
      manifest["key"].duplicated().sum())

print("\n========== INSPECTION COMPLETE ==========")
