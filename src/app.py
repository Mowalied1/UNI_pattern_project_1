import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageFilter
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
NAME_PATH = MODEL_DIR / "best_model_name.txt"

st.set_page_config(page_title="Digit Recognition", page_icon="🔢", layout="wide")

# ---------------------------------------------------------------- styling
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1150px;}
    .hero {
        padding: 1.6rem 1.8rem; border-radius: 18px; margin-bottom: 1.2rem;
        background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
        color: #fff;
    }
    .hero h1 {margin: 0; font-size: 2rem; color: #fff;}
    .hero p {margin: .35rem 0 0 0; opacity: .92; font-size: 1.02rem;}
    .digit-card {
        text-align: center; padding: 1.2rem .5rem; border-radius: 18px;
        background: linear-gradient(145deg, #4f46e5, #7c3aed); color: #fff;
        box-shadow: 0 8px 24px rgba(79,70,229,.30);
    }
    .digit-card .label {font-size: .9rem; letter-spacing: .08em; text-transform: uppercase; opacity: .85;}
    .digit-card .digit {font-size: 6.2rem; font-weight: 800; line-height: 1.05;}
    .digit-card .sub {font-size: .85rem; opacity: .85;}
    .pill {
        display: inline-block; padding: .25rem .8rem; border-radius: 999px;
        font-size: .85rem; font-weight: 600; margin-top: .6rem;
    }
    .pill.ok {background: rgba(34,197,94,.18); color: #16a34a;}
    .pill.warn {background: rgba(245,158,11,.20); color: #d97706;}
    .step {
        padding: .8rem 1rem; border-radius: 12px; margin-bottom: .5rem;
        background: rgba(127,127,127,.10); border-left: 4px solid #7c3aed;
    }
    div[data-testid="stMetric"] {
        background: rgba(127,127,127,.10); padding: .8rem 1rem; border-radius: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- models
if not MODEL_PATH.exists():
    st.error("Model file not found. First run `python src/train.py` from the project folder.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_all_models():
    files = {"KNN": "knn.joblib", "SVM": "svm.joblib", "Naive Bayes": "naive_bayes.joblib"}
    return {n: joblib.load(MODEL_DIR / f) for n, f in files.items() if (MODEL_DIR / f).exists()}


model = load_model()
all_models = load_all_models()
model_name = NAME_PATH.read_text(encoding="utf-8").strip() if NAME_PATH.exists() else "Best model"


@st.cache_data
def load_results():
    path = RESULT_DIR / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else None


# ---------------------------------------------------------------- image preparation
def prepare_image(uploaded_image):
    """Convert a user photo into a 28x28 MNIST-like vector."""
    img = Image.open(uploaded_image).convert("L")
    img.thumbnail((400, 400))  # work on a smaller copy: faster and more stable
    img = img.filter(ImageFilter.MedianFilter(5))  # removes small specks and noise
    gray = np.asarray(img, dtype=np.float32)
    # Estimate the paper brightness (ignores thin dark strokes and uneven light).
    bg_img = img.filter(ImageFilter.MaxFilter(41)).filter(ImageFilter.GaussianBlur(15))
    bg = np.asarray(bg_img, dtype=np.float32)
    ink = np.clip(bg - gray, 0, None)  # dark pen on lighter paper
    # Ignore the image borders (edges of the paper/board are not part of the digit).
    m = int(0.08 * min(ink.shape))
    ink[:m, :] = 0
    ink[-m:, :] = 0
    ink[:, :m] = 0
    ink[:, -m:] = 0
    top = np.percentile(ink, 99.5)
    if top < 12:
        raise ValueError("No clear digit was detected. Try a darker, clearer digit.")
    ink = np.clip(ink / top, 0, 1) * 255
    ink[ink < 0.40 * 255] = 0
    # Keep only the biggest connected shape (the digit), drop stray lines and dots.
    mask = np.asarray(
        Image.fromarray((ink > 0).astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(9))
    ) > 0
    labels, n = ndimage.label(mask)
    if n == 0:
        raise ValueError("No clear digit was detected. Try a darker, clearer digit.")
    sizes = ndimage.sum(ink > 0, labels, range(1, n + 1))
    ink[labels != (int(np.argmax(sizes)) + 1)] = 0
    ys, xs = np.where(ink > 0)
    ink_img = Image.fromarray(ink.astype(np.uint8))
    crop = ink_img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    # Keep the aspect ratio, fit the digit in 20x20 like MNIST, centered in 28x28.
    crop.thumbnail((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(crop, ((28 - crop.width) // 2, (28 - crop.height) // 2))
    # MNIST digits are centered by their center of mass, not by their bounding box.
    arr = np.asarray(canvas, dtype=np.float32)
    cy, cx = ndimage.center_of_mass(arr)
    arr = ndimage.shift(arr, (14 - cy, 14 - cx), order=1, mode="constant", cval=0)
    canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5))
    return np.asarray(canvas, dtype=np.float32).reshape(1, 784) / 255.0, canvas

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🔢 Digit Recognition")
    st.caption("Pattern Recognition course project")
    st.markdown(f"**Best model:** {model_name}")
    results_df = load_results()
    if results_df is not None:
        top = results_df.sort_values("Accuracy", ascending=False).iloc[0]
        st.metric("Best test accuracy", f"{top['Accuracy'] * 100:.2f}%")
    st.divider()
    st.subheader("📸 Tips for best results")
    st.markdown(
        "- Write **one digit**, big and centered\n"
        "- Use a **black marker** on **white paper**\n"
        "- Even light, **no shadows**, photo from above\n"
        "- Avoid filled-in or decorated digits"
    )

# ---------------------------------------------------------------- header
st.markdown(
    """
    <div class="hero">
      <h1>Handwritten Digit Recognition</h1>
      <p>Upload or capture a handwritten digit (0–9) and let KNN, SVM and Naive Bayes classify it.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_try, tab_results, tab_how = st.tabs(["🔍 Recognize", "📊 Model results", "ℹ️ How it works"])

# ---------------------------------------------------------------- tab 1: recognize
with tab_try:
    source = st.radio("Image source", ["Upload image", "Use camera"], horizontal=True, label_visibility="collapsed")
    if source == "Upload image":
        file = st.file_uploader("Choose an image of one digit", type=["png", "jpg", "jpeg"])
    else:
        file = st.camera_input("Take a photo of one digit")

    if file is None:
        st.info("👆 Add an image to start. The prediction appears automatically.")
    else:
        data = file.getvalue()
        try:
            features, processed = prepare_image(io.BytesIO(data))
        except Exception as exc:
            st.warning(str(exc))
            st.stop()

        col_orig, col_proc, col_res = st.columns([1.3, 1, 1.1], gap="large")
        with col_orig:
            st.markdown("**Original image**")
            st.image(data, width=300)
        with col_proc:
            st.markdown("**What the model sees (28×28)**")
            st.image(processed.resize((224, 224), Image.Resampling.NEAREST), width=224)

        predictions = {name: int(m.predict(features)[0]) for name, m in all_models.items()}
        best_pred = int(model.predict(features)[0])
        agree = len(set(predictions.values())) <= 1 if predictions else True

        with col_res:
            pill = (
                '<span class="pill ok">✔ All models agree</span>'
                if agree
                else '<span class="pill warn">⚠ Models disagree</span>'
            )
            st.markdown(
                f"""
                <div class="digit-card">
                  <div class="label">Predicted digit</div>
                  <div class="digit">{best_pred}</div>
                  <div class="sub">by {model_name} (best model)</div>
                </div>
                <div style="text-align:center">{pill}</div>
                """,
                unsafe_allow_html=True,
            )

        if predictions:
            st.markdown("#### Prediction of each classifier")
            cols = st.columns(len(predictions))
            for col, (name, pred) in zip(cols, predictions.items()):
                col.metric(name + (" ⭐" if name == model_name else ""), pred)
            if not agree:
                st.caption("The classifiers disagree, so try a clearer, larger, darker digit.")

# ---------------------------------------------------------------- tab 2: results
with tab_results:
    df = load_results()
    if df is None:
        st.info("Run `python src/train.py` to generate the evaluation results.")
    else:
        st.subheader("Comparison of the classifiers")
        shown = df.sort_values("Accuracy", ascending=False).reset_index(drop=True)
        st.dataframe(
            shown.style.format(
                {
                    "Accuracy": "{:.2%}",
                    "Precision (macro)": "{:.2%}",
                    "Recall (macro)": "{:.2%}",
                    "F1-score (macro)": "{:.2%}",
                    "Time (seconds)": "{:.2f}",
                }
            ),
            hide_index=True,
        )
        chart = shown.set_index("Model")[["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)"]]
        st.bar_chart(chart)

        st.subheader("Confusion matrices")
        names = [("KNN", "knn"), ("SVM", "svm"), ("Naive Bayes", "naive_bayes")]
        cm_tabs = st.tabs([n for n, _ in names])
        for tab, (n, key) in zip(cm_tabs, names):
            with tab:
                img_path = RESULT_DIR / f"confusion_matrix_{key}.png"
                if img_path.exists():
                    st.image(str(img_path), width=560)
                else:
                    st.caption("Not available yet.")

# ---------------------------------------------------------------- tab 3: how it works
with tab_how:
    st.subheader("Pipeline")
    steps = [
        ("1. Dataset", "MNIST: 70,000 handwritten digit images, 28×28 pixels."),
        ("2. Preprocessing", "Normalize pixels to [0, 1], flatten to 784 features, clean and center the uploaded photo."),
        ("3. Feature extraction", "PCA reduces 784 pixel features to 50 principal components."),
        ("4. Classification", "KNN, SVM (RBF kernel) and Gaussian Naive Bayes."),
        ("5. Evaluation", "Accuracy, Precision, Recall, F1-score and confusion matrices."),
    ]
    for title, text in steps:
        st.markdown(f'<div class="step"><b>{title}</b><br>{text}</div>', unsafe_allow_html=True)
    st.caption(
        "Accuracy on the MNIST test set is higher than on personal photos, because handwriting style, "
        "pen thickness and lighting differ from the training data."
    )
