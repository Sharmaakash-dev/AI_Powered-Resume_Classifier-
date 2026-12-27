"""Retrain the model:  python train.py path/to/Resume.csv

Writes model.joblib and metrics.json. The dataset itself is not needed by the app,
so do not upload it to a public repository.
"""
import csv
import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from text_utils import TOKEN_PATTERN, clean_text

SAME_LABEL = {
    "ADVOCATE": "Advocate", "ARTS": "Arts", "SALES": "Sales",
    "FITNESS": "Health and fitness", "Data Scientist": "Data Science",
}


def load(path):
    """Each line of this CSV is wrapped in an extra layer of quotes; unwrap it."""
    csv.field_size_limit(10**8)
    rows, skipped = [], 0
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in list(csv.reader(handle))[1:]:
            if len(row) == 1:
                row = next(csv.reader(row))
            # id, category, text are enough; trailing columns are not used.
            if len(row) >= 3 and row[0].isdigit() and len(row[2].strip()) >= 100:
                rows.append((row[1].strip(), row[2]))
            else:
                skipped += 1
    data = pd.DataFrame(rows, columns=["category", "text"])
    data["category"] = data["category"].replace(SAME_LABEL)
    data["text"] = data["text"].map(clean_text)
    before = len(data)
    data = data.drop_duplicates("text").reset_index(drop=True)
    return data, {"rows_used": len(data), "rows_skipped": skipped, "duplicates_removed": before - len(data)}


def build():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                        min_df=2, max_features=30000, token_pattern=TOKEN_PATTERN),
        LogisticRegression(C=10, class_weight="balanced", max_iter=3000),
    )


def main(path):
    data, info = load(path)
    x, y = data["text"], data["category"]

    # Keep near-identical resumes in the same fold so they cannot leak.
    similar = cosine_similarity(TfidfVectorizer(sublinear_tf=True, stop_words="english").fit_transform(x))
    _, groups = connected_components(csr_matrix(similar > 0.9), directed=False)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)

    probabilities = cross_val_predict(build(), x, y, groups=groups, cv=folds, method="predict_proba")
    classes = np.array(sorted(y.unique()))
    order = probabilities.argsort(axis=1)[:, ::-1]
    predicted, top = classes[order[:, 0]], probabilities.max(axis=1)

    report = classification_report(y, predicted, output_dict=True, zero_division=0)
    metrics = {
        **info,
        "categories": len(classes),
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, average="macro"),
        "top3_accuracy": float(np.mean([t in classes[o[:3]] for t, o in zip(y, order)])),
        "thresholds": {
            str(t): {"share_answered": float((top >= t).mean()),
                     "accuracy": accuracy_score(y[top >= t], predicted[top >= t])}
            for t in (0.2, 0.3, 0.4, 0.5)
        },
        "per_category": {c: {"recall": report[c]["recall"], "resumes": int(report[c]["support"])} for c in classes},
    }

    model = build().fit(x, y)
    final = model[-1]
    final.coef_, final.intercept_ = final.coef_.astype(np.float32), final.intercept_.astype(np.float32)
    joblib.dump({"model": model, "sklearn": sklearn.__version__}, "model.joblib", compress=3)
    with open("metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=1)
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_category"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
