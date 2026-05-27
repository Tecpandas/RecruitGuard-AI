# RecruitGuard-AI

**AI-Powered Recruitment Scam Detection & Job Intelligence Platform**

NLP + ML platform that classifies recruitment messages (emails, LinkedIn DMs, WhatsApp hiring texts, internship offers) as **Genuine** or **Scam Risk**, with explainable signals for recruiters and job seekers.

## Problem

Fake job postings and phishing recruitment messages are common. Paste suspicious text and get a fraud risk prediction backed by machine learning.

## Tech stack

| Area | Tech |
|------|------|
| NLP | TF-IDF |
| ML | Logistic Regression |
| Backend | Flask (Phase 3) |
| Analytics | Power BI (Phase 2) |
| Database | SQLite (Phase 2) |
| Frontend | HTML/CSS (Phase 3) |

## Project structure

```
RecruitGuard-AI/
├── data/
│   └── fake_job_postings.csv
├── templates/          # Phase 3
├── static/             # Phase 3
├── ml_model.py
├── model.pkl           # generated
├── vectorizer.pkl      # generated
└── requirements.txt
```

## Setup

1. Place the [Fake Job Postings](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-job-posting-prediction) CSV at `data/fake_job_postings.csv`.

2. Create a virtual environment and install dependencies:

```powershell
cd RecruitGuard-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

3. Train the model:

```powershell
python ml_model.py
```

This prints accuracy and a classification report, and saves `model.pkl` and `vectorizer.pkl`.

## Roadmap

- **Phase 1 (current):** Core ML — scam detection, text classification, risk score artifacts
- **Phase 2:** Analytics — scam keyword trends, fake company analysis, Power BI dashboard
- **Phase 3:** Flask app — paste message UI, predictions, highlighted suspicious text

## License

Educational / portfolio use. Dataset subject to Kaggle terms.
