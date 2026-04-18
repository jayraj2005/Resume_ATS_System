# 🎯 ATS Resume Screener — AI-Powered Resume Screening System

An intelligent Applicant Tracking System (ATS) built with **Streamlit** that automatically screens and ranks resumes against job descriptions using NLP and machine learning.

---

## 🚀 Features

- **Multi-format Support**: Upload PDF, DOCX, and TXT resumes
- **TF-IDF Semantic Matching**: Deep text vectorization with bigram support
- **Keyword Analysis**: Identifies matched and missing JD keywords
- **Skills Intelligence**: Detects 200+ technical skills across 6 categories
- **Experience Detection**: Automatically identifies seniority level
- **Contact Extraction**: Pulls email, phone, LinkedIn, GitHub
- **Interactive Analytics**: Plotly charts for score distribution & comparison
- **Export Results**: Download as CSV or JSON
- **Configurable Thresholds**: Adjust minimum scores and top-N display

---

## 📁 Project Structure

```
resume-screening-ats/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md              
├── models/
│   ├── preprocess.py       # NLTK text cleaning & lemmatization
│   ├── vectorizer.py       # TF-IDF vectorization
│   └── similarity.py       # Cosine similarity & ranking engine
├── utils/
│   ├── file_parser.py      # PDF/DOCX/TXT text extraction
│   └── skills_extractor.py # Skills & contact extraction
├── data/
│   └── sample_jd.txt       # Sample job description
└── uploads/                # Uploaded resume storage
```

---

## ⚙️ Installation & Setup

### 1. Clone / Download the project

```bash
cd resume-screening-ats
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK data (auto-downloaded on first run)

```python
python -c "import nltk; nltk.download('all')"
```

### 5. Run the application

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 🧠 How It Works

| Step | Process | Details |
|------|---------|---------|
| 1 | File Parsing | Extract text from PDF/DOCX/TXT |
| 2 | Preprocessing | Tokenize, remove stopwords, lemmatize |
| 3 | Vectorization | TF-IDF with unigrams + bigrams |
| 4 | Similarity | Cosine similarity score (0–1) |
| 5 | Keyword Overlap | Match/missing keywords from JD |
| 6 | Final Score | 60% TF-IDF + 40% Keyword Match |
| 7 | Ranking | Sort by score descending |

---

## 🎯 Scoring Guide

| Score | Fit Level | Recommendation |
|-------|-----------|----------------|
| 70–100% | 🟢 Strong Match | Priority shortlist |
| 45–69% | 🟡 Moderate Match | Consider for interview |
| 0–44% | 🔴 Weak Match | Likely not a fit |

---

## 📦 Dependencies

- `streamlit` — Web app framework
- `PyPDF2` — PDF text extraction
- `python-docx` — DOCX text extraction
- `scikit-learn` — TF-IDF vectorization & cosine similarity
- `nltk` — NLP preprocessing
- `pandas` — Data manipulation
- `plotly` — Interactive charts
- `numpy` — Numerical computing

---

## 💡 Usage Tips

1. **Better JD = Better Results**: Include detailed skills, responsibilities, and qualifications
2. **Text-based PDFs work best**: Scanned/image PDFs may have limited extraction
3. **Multiple resumes**: Upload in bulk for batch screening
4. **Adjust thresholds**: Use the sidebar to fine-tune minimum score
5. **Load Sample JD**: Use the button to test with a pre-built Data Scientist JD

---

## 🔧 Configuration (Sidebar)

| Setting | Description |
|---------|-------------|
| Minimum Match Score | Filter out candidates below this % |
| Show Top N | Limit displayed results |
| Show Keywords | Toggle matched keyword display |
| Show Missing | Toggle missing keyword display |
| Show Sections | Toggle per-section score breakdown |
| Show Skills Analysis | Toggle detected skills display |
| Export Format | Choose CSV or JSON export |
