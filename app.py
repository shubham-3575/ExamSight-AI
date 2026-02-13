# app.py

import streamlit as st
import pandas as pd
from utils import extract_questions_from_pdf, analyze_questions

st.set_page_config(
    page_title="ExamSight AI",
    page_icon="🧠",
    layout="wide"
)

def inject_css():
    st.markdown("""
    <style>
        body {
            background: radial-gradient(circle at top left, #1b3b6f, #020617);
        }
        .stApp {
            background: radial-gradient(circle at top left, #1b3b6f, #020617);
        }

        h1, h2, h3, h4, p, label, span, .stMarkdown, .stText, .stFileUploader, .stAlert {
            color: #f9fbff !important;
        }

        /* File uploader styling */
        .stFileUploader {
            background-color: rgba(15, 23, 42, 0.95) !important;
            padding: 0.75rem 1rem;
            border-radius: 12px;
            max-width: 450px;              /* reduced width */
            margin-left: auto;             /* center horizontally */
            margin-right: auto;
        }

        .stFileUploader > label {
            font-weight: 600;
            color: #e5f0ff !important;
        }

        .stFileUploader div[data-baseweb="file-uploader"] {
            background-color: transparent !important;
            border-radius: 10px;
            border: 1px dashed #38bdf8;
            color: #e5f0ff !important;
        }

        /* Inner white drop area */
        .stFileUploader div[data-testid="stFileUploaderDropzone"] {
            background-color: rgba(15, 23, 42, 0.95) !important;
            border-radius: 10px !important;
            border: 1px dashed #38bdf8 !important;
            color: #e5f0ff !important;
            opacity: 1 !important;
        }

        .stFileUploader div[data-testid="stFileUploaderDropzone"] *,
        .stFileUploader div[data-testid="stFileUploaderDropzone"] span,
        .stFileUploader div[data-testid="stFileUploaderDropzone"] p {
            color: #38bdf8 !important;  /* bright blue */
            fill: #38bdf8 !important;
            opacity: 1 !important;
        }

        /* Uploaded files list (file names and sizes) */
        .stFileUploader ul,
        .stFileUploader li,
        .stFileUploader li span {
            color: #e5f0ff !important;
        }

        .stFileUploader div[data-testid="stFileUploaderFileName"],
        .stFileUploader div[data-testid="stFileUploaderFileSize"] {
            color: #e5f0ff !important;
        }

        .stFileUploader div[data-testid="stFileUploaderDropzoneInstructions"] {
            color: #cbd5f5 !important;
        }

        .stFileUploader button {
            background: #e0edff !important;          /* light blue background */
            color: #1d4ed8 !important;               /* strong blue text */
            border: 1px solid #2563eb !important;    /* blue border */
        }

        .stButton>button {
            background: linear-gradient(135deg, #2563eb, #1d4ed8);
            color: white;
            border-radius: 8px;
            height: 3em;
            font-weight: 600;
            border: none;
            box-shadow: 0 10px 25px rgba(37, 99, 235, 0.35);
        }

        .stDownloadButton>button {
            background: linear-gradient(135deg, #0ea5e9, #0369a1);
            color: white;
            border-radius: 8px;
            height: 3em;
            font-weight: 600;
            border: none;
            box-shadow: 0 10px 25px rgba(14, 165, 233, 0.35);
        }
    </style>
    """, unsafe_allow_html=True)

st.markdown("""
<h1 style='text-align:center; color:#f9fbff;'>ExamSight AI</h1>
<h4 style='text-align:center; color:#cbd5f5;'>
AI-Powered Exam Question Prediction Engine
</h4>
""", unsafe_allow_html=True)

inject_css()

st.set_page_config(page_title="Exam Question Predictor")

st.markdown(
    "<h2 style='text-align:center; color:#f9fbff;'>📘 Exam Question Probability Predictor</h2>",
    unsafe_allow_html=True,
)

uploaded_files = st.file_uploader(
    "Upload Question Papers (PDF)",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    all_questions = []

    for file in uploaded_files:
        questions = extract_questions_from_pdf(file)
        for q in questions:
            all_questions.append({
                "source_file": file.name,
                "question": q
            })

    df = pd.DataFrame(all_questions)
    df = df.drop_duplicates()

    st.success(f"Extracted {len(df)} questions ✅")

    if st.button("Analyze Probability"):
        result = analyze_questions(df)

        st.subheader("🔮 Most Likely Questions")
        st.dataframe(result, use_container_width=True, hide_index=True)

        # Download option
        csv = result.to_csv(index=False).encode('utf-8')
        st.download_button(
            "Download Prediction CSV",
            csv,
            "predicted_questions.csv",
            "text/csv"
        )