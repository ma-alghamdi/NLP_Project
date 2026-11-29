"""
NLP Review Sentiment Analysis — Model Comparison Plots
Compares Logistic Regression (using TF-IDF features) with fine-tuned RoBERTa.

Required input files in the same folder as this script:
1) TFIDF_Method1_Files-3.zip
   containing: tfidf_results/tfidf_test_predictions.csv
2) roberta_test_predictions.xls
   Note: this uploaded file contains CSV-formatted data despite its .xls extension.

Run:
    pip install pandas matplotlib scikit-learn
    python generate_comparison_plots.py

Outputs:
    overall_performance_comparison.png
    confusion_matrix_comparison.png
    negation_performance_comparison.png
    comparison_metrics.csv
"""

from pathlib import Path
import zipfile
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report
)

HERE = Path(__file__).resolve().parent
TFIDF_ZIP = HERE / "TFIDF_Method1_Files-3.zip"
ROBERTA_FILE = HERE / "roberta_test_predictions.xls"
OUTPUT_DIR = HERE / "comparison_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# -------------------- 1. Load prediction files --------------------
if not TFIDF_ZIP.exists():
    raise FileNotFoundError(f"Missing input file: {TFIDF_ZIP.name}")
if not ROBERTA_FILE.exists():
    raise FileNotFoundError(f"Missing input file: {ROBERTA_FILE.name}")

with zipfile.ZipFile(TFIDF_ZIP, "r") as archive:
    tfidf_csv_path = "tfidf_results/tfidf_test_predictions.csv"
    if tfidf_csv_path not in archive.namelist():
        raise FileNotFoundError(f"{tfidf_csv_path} was not found inside {TFIDF_ZIP.name}")
    from io import BytesIO
    logistic_df = pd.read_csv(BytesIO(archive.read(tfidf_csv_path)))

# The .xls-named RoBERTa file is CSV-formatted, so read it as CSV.
roberta_df = pd.read_csv(ROBERTA_FILE)

required_lr = {"text", "label", "prediction", "domain"}
required_rb = {"text", "label", "prediction", "domain", "condition"}
if not required_lr.issubset(logistic_df.columns):
    raise ValueError(f"Logistic Regression file is missing columns: {required_lr - set(logistic_df.columns)}")
if not required_rb.issubset(roberta_df.columns):
    raise ValueError(f"RoBERTa file is missing columns: {required_rb - set(roberta_df.columns)}")

# Confirm both models were evaluated on exactly the same test rows.
same_rows = (
    len(logistic_df) == len(roberta_df)
    and logistic_df["text"].equals(roberta_df["text"])
    and logistic_df["label"].equals(roberta_df["label"])
    and logistic_df["domain"].equals(roberta_df["domain"])
)
if not same_rows:
    raise ValueError(
        "The two prediction files do not have identical test rows/order. "
        "Do not compare them until they are aligned."
    )

y_true = logistic_df["label"].astype(int)
lr_pred = logistic_df["prediction"].astype(int)
rb_pred = roberta_df["prediction"].astype(int)

# Use the same condition labels for both models, taken from the RoBERTa export.
conditions = roberta_df["condition"].fillna("Unspecified")

# -------------------- 2. Calculate overall metrics --------------------
models = {
    "Logistic Regression": lr_pred,
    "RoBERTa": rb_pred,
}
metrics = []
for model_name, predictions in models.items():
    metrics.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Macro F1": f1_score(y_true, predictions, average="macro", labels=[0, 1], zero_division=0),
        "Correct": int((y_true == predictions).sum()),
        "Errors": int((y_true != predictions).sum()),
    })

metrics_df = pd.DataFrame(metrics)
metrics_df.to_csv(OUTPUT_DIR / "comparison_metrics.csv", index=False)

# -------------------- 3. Overall Accuracy and Macro-F1 chart --------------------
x = np.arange(len(metrics_df))
width = 0.34
fig, ax = plt.subplots(figsize=(9, 5))
bars1 = ax.bar(x - width/2, metrics_df["Accuracy"] * 100, width, label="Accuracy")
bars2 = ax.bar(x + width/2, metrics_df["Macro F1"] * 100, width, label="Macro F1")
ax.set_title("Overall Model Performance")
ax.set_ylabel("Score (%)")
ax.set_xticks(x)
ax.set_xticklabels(metrics_df["Model"])
ax.set_ylim(0, 110)
ax.legend()
for bars in (bars1, bars2):
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{bar.get_height():.2f}%", ha="center", va="bottom")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "overall_performance_comparison.png", dpi=300)
plt.close(fig)

# -------------------- 4. Confusion matrices --------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (model_name, predictions) in zip(axes, models.items()):
    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    image = ax.imshow(cm)
    ax.set_title(model_name)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_xticks([0, 1], ["Negative", "Positive"])
    ax.set_yticks([0, 1], ["Negative", "Positive"])
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center")
fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="Number of reviews")
fig.suptitle("Confusion Matrix Comparison")
fig.savefig(OUTPUT_DIR / "confusion_matrix_comparison.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# -------------------- 5. Metrics by negation condition --------------------
condition_rows = []
for condition in ["Adjacent", "Distant", "Control"]:
    mask = conditions.eq(condition)
    if not mask.any():
        continue
    actual = y_true[mask]
    condition_rows.append({
        "Condition": condition,
        "N": int(mask.sum()),
        "Logistic Regression Accuracy": accuracy_score(actual, lr_pred[mask]),
        "Logistic Regression Macro F1": f1_score(
            actual, lr_pred[mask], average="macro", labels=[0, 1], zero_division=0
        ),
        "RoBERTa Accuracy": accuracy_score(actual, rb_pred[mask]),
        "RoBERTa Macro F1": f1_score(
            actual, rb_pred[mask], average="macro", labels=[0, 1], zero_division=0
        ),
    })

condition_df = pd.DataFrame(condition_rows)
condition_df.to_csv(OUTPUT_DIR / "negation_condition_metrics.csv", index=False)

if not condition_df.empty:
    x = np.arange(len(condition_df))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width/2, condition_df["Logistic Regression Accuracy"] * 100,
                   width, label="Logistic Regression")
    bars2 = ax.bar(x + width/2, condition_df["RoBERTa Accuracy"] * 100,
                   width, label="RoBERTa")
    ax.set_title("Accuracy by Negation Condition")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.Condition}\n(n={r.N})" for r in condition_df.itertuples()])
    ax.set_ylim(0, 115)
    ax.legend()
    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f"{bar.get_height():.2f}%", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "negation_performance_comparison.png", dpi=300)
    plt.close(fig)

# -------------------- 6. Print a short results summary --------------------
print("\nOverall comparison:")
print(metrics_df.to_string(index=False, formatters={
    "Accuracy": "{:.4f}".format,
    "Macro F1": "{:.4f}".format,
}))
print("\nNegation-condition comparison:")
if not condition_df.empty:
    print(condition_df.to_string(index=False))
print(f"\nAll charts and metric CSV files were saved in:\n{OUTPUT_DIR}")
print("\nNote: Adjacent and Distant subsets are small; interpret their scores cautiously.")
