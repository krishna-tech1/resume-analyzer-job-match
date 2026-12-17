# Resume Analyzer & Job Match System

NLP-powered resume screening and job-matching web app built with **Python**, **Streamlit**, **pdfplumber**, **scikit-learn (TF-IDF + cosine similarity)**, and **FuzzyWuzzy**.

## Tech Stack

- Python & Streamlit
- pdfplumber (PDF text extraction)
- scikit-learn (TF-IDF Vectorizer & Cosine Similarity)
- FuzzyWuzzy & python-Levenshtein

## Project Structure

- `app.py` — Streamlit UI, skill extraction engine, and match scoring logic
- `requirements.txt` — Python dependencies

## Getting Started

```bash
git clone https://github.com/krishna-tech1/resume-analyzer-job-match.git
cd resume-analyzer-job-match && pip install -r requirements.txt
streamlit run app.py
```

## License

Licensed under the [MIT License](./LICENSE).
