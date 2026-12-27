"""AI-Powered Resume Classifier.  Run with: streamlit run app.py"""
import json
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from docx import Document
from pypdf import PdfReader

from text_utils import clean_text

HERE = Path(__file__).parent
LOW_CONFIDENCE = 0.30
MIN_WORDS = 30
MAX_MB = 5

st.set_page_config(page_title="Resume Classifier", page_icon="📄")


@st.cache_resource
def load_model():
    return joblib.load(HERE / "model.joblib")["model"]


@st.cache_data
def load_metrics():
    return json.loads((HERE / "metrics.json").read_text())


def label(name):
    """Show 'INFORMATION-TECHNOLOGY' as 'Information Technology'."""
    if name in {"HR", "BPO", "PMO"} or not name.isupper():
        return name
    return name.replace("-", " ").title()


def read_file(upload):
    data = upload.getvalue()
    suffix = Path(upload.name).suffix.lower()
    if suffix == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(data)).pages)
    if suffix == ".docx":
        document = Document(BytesIO(data))
        parts = [p.text for p in document.paragraphs]
        parts += [cell.text for t in document.tables for row in t.rows for cell in row.cells]
        return "\n".join(parts)
    return data.decode("utf-8", errors="replace")


model, metrics = load_model(), load_metrics()

st.title("📄 AI-Powered Resume Classifier")
st.write("Suggests the job category that best matches a resume.")
st.caption("Uploaded resumes are processed in memory and are not saved by this app.")

classify_tab, about_tab = st.tabs(["Classify", "About the model"])

with classify_tab:
    method = st.radio("Input", ["Paste text", "Upload file"], horizontal=True, label_visibility="collapsed")
    text = ""
    if method == "Paste text":
        text = st.text_area("Resume text", height=260, max_chars=50000, placeholder="Paste the resume here...")
    else:
        upload = st.file_uploader(f"PDF, Word or text file (up to {MAX_MB} MB)", type=["pdf", "docx", "txt"])
        if upload and upload.size > MAX_MB * 1024 * 1024:
            st.error(f"That file is larger than {MAX_MB} MB.")
        elif upload:
            try:
                text = read_file(upload)
            except Exception:
                st.error("Could not read that file. It may be damaged or password-protected.")
            else:
                if not text.strip():
                    st.error("No text found. Scanned or image-only files are not supported.")

    if st.button("Classify", type="primary", disabled=not text.strip()):
        cleaned = clean_text(text)
        if len(cleaned.split()) < MIN_WORDS:
            st.warning(f"Please provide at least {MIN_WORDS} words of resume text.")
        else:
            scores = pd.Series(model.predict_proba([cleaned])[0], index=model.classes_)
            top = scores.nlargest(3)
            if top.iloc[0] < LOW_CONFIDENCE:
                st.warning("Not sure. This resume does not clearly match one category. Closest matches are below.")
            else:
                st.success(f"Best match: **{label(top.index[0])}**")
            for name, score in top.items():
                st.progress(float(score), text=f"{label(name)}: {score:.0%}")
            st.caption("A suggestion only. Do not use it on its own to accept or reject a candidate.")

with about_tab:
    a, b = st.columns(2)
    a.metric("Top answer correct", f"{metrics['accuracy']:.0%}")
    b.metric("Correct answer in top 3", f"{metrics['top3_accuracy']:.0%}")
    st.write(
        f"Measured by 5-fold cross-validation on {metrics['rows_used']:,} resumes in "
        f"{metrics['categories']} categories. Resumes unlike the training data may score worse."
    )
    st.dataframe(
        pd.DataFrame(
            [{"Category": label(c), "Resumes": v["resumes"], "Found correctly": f"{v['recall']:.0%}"}
             for c, v in metrics["per_category"].items()]
        ).sort_values("Category"),
        hide_index=True,
        width="stretch",
    )
