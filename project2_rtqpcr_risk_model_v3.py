"""
RT-qPCR Respiratory Panel Classification (Logistic Regression)
Dataset: anonymized respiratory test panel (2024)

Goal: predict gold-standard positivity (y=1) using Ct values and assay metadata.
Outputs: ROC curve, confusion matrix, coefficients table.
Author: Niusha Bagheri
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, auc, confusion_matrix

DATA_PATH = "data/rtqpcr_respiratory_2024_dataset.csv"
OUT_DIR = "outputs"

def main():
    df = pd.read_csv(DATA_PATH)

    X = df[["Ct_filled","Sample_Type","Assay","Detected"]]
    y = df["y"]

    cat = ["Sample_Type","Assay","Detected"]
    num = ["Ct_filled"]

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", StandardScaler(), num)
    ])

    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    pipe = Pipeline([("pre", pre), ("model", model)])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    mean_fpr = np.linspace(0, 1, 200)
    tprs, aucs = [], []

    for tr, te in cv.split(X, y):
        pipe.fit(X.iloc[tr], y.iloc[tr])
        prob = pipe.predict_proba(X.iloc[te])[:,1]
        fpr, tpr, _ = roc_curve(y.iloc[te], prob)
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0
        aucs.append(auc(fpr, tpr))

    mean_tpr = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
    mean_auc = auc(mean_fpr, mean_tpr)
    std_auc = np.std(aucs)

    plt.figure()
    plt.plot(mean_fpr, mean_tpr)
    plt.plot([0,1],[0,1])
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve (5-fold CV) — AUC = {mean_auc:.2f} ± {std_auc:.2f}")
    plt.savefig(f"{OUT_DIR}/rtqpcr_roc_curve.png", dpi=200, bbox_inches="tight")
    plt.close()

    pipe.fit(X, y)
    probs = pipe.predict_proba(X)[:,1]
    pred = (probs >= 0.50).astype(int)
    cm = confusion_matrix(y, pred)

    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix (threshold=0.50) — Niusha Portfolio (2024)")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i,j]), ha="center", va="center")
    plt.savefig(f"{OUT_DIR}/rtqpcr_confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close()

    feature_names = list(pipe.named_steps["pre"].get_feature_names_out())
    coefs = pipe.named_steps["model"].coef_[0]
    coef_df = (pd.DataFrame({"feature": feature_names, "coef": coefs})
               .sort_values("coef", ascending=False))
    coef_df.to_csv(f"{OUT_DIR}/logistic_coefficients.csv", index=False)

    print("Done. Outputs saved to /outputs")
    print(f"Mean AUC (5-fold CV): {mean_auc:.2f} ± {std_auc:.2f}")

if __name__ == "__main__":
    main()
print("Finished ✅ — results saved in outputs/")
