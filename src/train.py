from pathlib import Path
import json
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


def augment(x, seed=42):
    """Make slightly shifted / thicker copies so the model copes with real photos."""
    rng = np.random.default_rng(seed)
    out = np.empty_like(x)
    for i, flat in enumerate(x):
        img = flat.reshape(28, 28)
        if rng.random() < 0.5:
            img = ndimage.grey_dilation(img, size=(2, 2))  # thicker strokes
        dy, dx = rng.integers(-2, 3, size=2)
        img = ndimage.shift(img, (dy, dx), order=1, mode="constant", cval=0)
        out[i] = np.clip(img, 0, 1).reshape(784)
    return out


def main():
    print("=" * 65)
    print("HANDWRITTEN DIGIT RECOGNITION - MODEL TRAINING")
    print("=" * 65)

    print("\n[1/5] Loading MNIST dataset (needs internet the first time)...")
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, parser="liac-arff")
    y = y.astype(int)
    X = X.astype("float32") / 255.0  # normalization to [0, 1]
    x_train, x_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]

    # Stratified subset so training is fast on a laptop.
    x_train, _, y_train, _ = train_test_split(
        x_train, y_train, train_size=15000, random_state=42, stratify=y_train
    )
    x_test, _, y_test, _ = train_test_split(
        x_test, y_test, train_size=3000, random_state=42, stratify=y_test
    )
    # Add augmented copies (test set stays untouched and clean).
    x_train = np.vstack([x_train, augment(x_train)])
    y_train = np.concatenate([y_train, y_train])
    print(f"Training images: {len(x_train)} (with augmentation) | Test images: {len(x_test)}")

    print("\n[2/5] Defining classifiers...")
    classifiers = {
        "KNN": Pipeline([
            ("pca", PCA(n_components=50, random_state=42)),
            ("classifier", KNeighborsClassifier(n_neighbors=3, weights="distance"))
        ]),
        "SVM": Pipeline([
            ("pca", PCA(n_components=50, random_state=42)),
            ("classifier", SVC(kernel="rbf", C=5, gamma="scale"))
        ]),
        "Naive Bayes": Pipeline([
            ("pca", PCA(n_components=50, random_state=42)),
            ("classifier", GaussianNB())
        ])
    }

    records = []
    best_name, best_score = None, -1.0

    print("\n[3/5] Training and evaluating...")
    for name, model in classifiers.items():
        print(f"\n--- {name} ---")
        start = time.time()
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        elapsed = time.time() - start

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision (macro)": precision_score(y_test, predictions, average="macro", zero_division=0),
            "Recall (macro)": recall_score(y_test, predictions, average="macro", zero_division=0),
            "F1-score (macro)": f1_score(y_test, predictions, average="macro", zero_division=0),
            "Time (seconds)": round(elapsed, 2)
        }
        records.append(metrics)
        print(classification_report(y_test, predictions, zero_division=0, digits=4))

        cm = confusion_matrix(y_test, predictions)
        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay(cm, display_labels=range(10)).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        ax.set_title(f"Confusion Matrix - {name}")
        fig.tight_layout()
        fig.savefig(RESULT_DIR / f"confusion_matrix_{name.lower().replace(' ', '_')}.png", dpi=160)
        plt.close(fig)

        joblib.dump(model, MODEL_DIR / f"{name.lower().replace(' ', '_')}.joblib")

        if metrics["Accuracy"] > best_score:
            best_name, best_score = name, metrics["Accuracy"]
            joblib.dump(model, MODEL_DIR / "best_model.joblib")
            (MODEL_DIR / "best_model_name.txt").write_text(name, encoding="utf-8")

    print("\n[4/5] Saving comparison results...")
    df = pd.DataFrame(records).sort_values("Accuracy", ascending=False)
    df.to_csv(RESULT_DIR / "model_comparison.csv", index=False)
    (RESULT_DIR / "metrics.json").write_text(json.dumps(records, indent=4), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(df["Model"], df["Accuracy"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Comparison of Pattern Recognition Classifiers")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "accuracy_comparison.png", dpi=160)
    plt.close(fig)

    print("\n[5/5] Training completed.")
    print(df.to_string(index=False))
    print(f"\nBest model: {best_name} | Accuracy: {best_score:.4f}")
    print(f"Saved model: {MODEL_DIR / 'best_model.joblib'}")
    print(f"Saved charts and metrics in: {RESULT_DIR}")


if __name__ == "__main__":
    main()
