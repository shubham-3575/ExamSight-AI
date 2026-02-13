# utils.py

import re
import PyPDF2
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
import nltk
from nltk.corpus import stopwords
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
# -----------------------------
# DISCARD KEYWORDS & PATTERNS
# -----------------------------

DISCARD_KEYWORDS = [
    # University / College Info
    "university", "college", "institute", "autonomous",
    "affiliated", "engineering", "technology",
    "academic year", "regulation", "naac", "nba",

    # Exam Details
    "subject", "subject code", "course code", "branch",
    "duration", "time", "date", "maximum marks",
    "max marks", "mid exam", "end exam",
    "internal exam", "external exam",

    # Instructions
    "instruction", "attempt", "answer all",
    "choose any", "compulsory", "carry marks",
    "draw neat", "assume suitable",

    # Sections
    "section", "part", "short answer",
    "long answer", "very short answer",

    # Page & Footer
    "page", "confidential", "controller",
    "examinations", "printed",

    # Codes / Sets
    "set a", "set b", "set c",
    "code no", "qp code", "hall ticket"
]


# -----------------------------
# REGEX PATTERNS TO REMOVE
# -----------------------------

DISCARD_PATTERNS = [
    r"\(\d+\s*[mM]?\)",          # (5M), (10)
    r"\[\d+\]",                  # [5]
    r"\d+\s*[xX×]\s*\d+",        # 10 x 2
    r"^\d+\s*$",                 # single number line
    r"^page\s*\d+",              # page 1
    r"^set\s*[a-zA-Z]",          # Set A
    r"^code\s*no",               # Code No
    r"^hall\s*ticket",           # Hall Ticket
    r"^or$",                     # OR
    r"^\(or\)$",                 # (OR)
    r"^either$",                 # Either
]


INSTRUCTION_PHRASES = [
    "answer all",
    "attempt any",
    "choose any",
    "carry",
    "draw diagrams",
    "assume suitable",
    "all questions",
    "compulsory",
    "write short notes on the following",
]

# -----------------------------
# FILTER FUNCTION
# -----------------------------
def remove_question_number(text):
    return re.sub(r"^(Q?\d+[\.\)]\s*)", "", text).strip()

def is_valid_question_line(line):
    clean_line = line.strip().lower()

    if not clean_line:
        return False

    if len(clean_line.split()) < 4:
        return False

    for phrase in INSTRUCTION_PHRASES:
        if phrase in clean_line:
            return False
    # Remove keyword-based noise ONLY if line starts with it
    for keyword in DISCARD_KEYWORDS:
        if clean_line.startswith(keyword):
            return False

    # Remove regex-based patterns
    for pattern in DISCARD_PATTERNS:
        if re.search(pattern, clean_line):
            return False

    return True


def extract_questions_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    full_text = ""

    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"

    lines = full_text.split("\n")

    pattern = r"^(Q?\d+[\.\)]|\d+\.)\s+"

    questions = []
    skip_section = False

    for line in lines:
        clean_line = line.strip()

        # 🔴 Skip Instructions section
        if "instruction" in clean_line.lower():
            skip_section = True
            continue

        # Stop skipping if we reach Section A or first question
        if re.match(pattern, clean_line):
            skip_section = False

        if skip_section:
            continue

        # ✅ Only collect numbered questions
        if re.match(pattern, clean_line) and is_valid_question_line(clean_line):
            questions.append(clean_line)

    return questions


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)



from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def analyze_questions(df):

    df["question"] = df["question"].apply(remove_question_number)

    df = df.sort_values("question").reset_index(drop=True)

    df["cleaned"] = df["question"].apply(clean_text)

    vectorizer = TfidfVectorizer(
    ngram_range=(1,3),
    stop_words='english',
    min_df=1
)
    X = vectorizer.fit_transform(df["cleaned"])

    similarity_matrix = cosine_similarity(X)

    threshold = 0.65  # similarity threshold
    visited = set()
    groups = []

    for i in range(len(df)):
        if i in visited:
            continue

        similar_indices = np.where(similarity_matrix[i] >= threshold)[0]
        visited.update(similar_indices)

        group_questions = df.iloc[similar_indices]["question"].tolist()

        groups.append({
            "Representative Question": max(set(group_questions), key=group_questions.count),
            "Frequency": len(group_questions)
        })

    result = pd.DataFrame(groups)
    result["Probability"] = result["Frequency"] / result["Frequency"].sum()
    result = result.sort_values("Probability", ascending=False).reset_index(drop=True)

    return result