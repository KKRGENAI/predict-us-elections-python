# Predict US Elections with Python & Machine Learning

> **A beginner-friendly step-by-step Machine Learning project by [KKR GenAI Innovations](https://kkrgenaiinnovations.com/)**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2+-orange.svg)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## What This Project Does

This project trains a Machine Learning classifier on historical US Presidential Election data (1948–2020) and predicts whether the **Republican** or **Democrat** candidate will win, based on:

- GDP growth rate
- Unemployment rate
- Presidential approval rating
- Average polling difference (R minus D)
- Whether the incumbent president is running

Three models are compared: **Logistic Regression**, **Decision Tree**, and **Random Forest**.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/KKRGENAI/predict-us-elections-python.git
cd predict-us-elections-python

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the prediction script
python predict_elections.py
```

---

## Project Files

| File | Description |
|------|-------------|
| `predict_elections.py` | Main Python script — loads data, trains models, predicts, visualizes |
| `election_data.csv` | Historical US election dataset (1948–2020, 19 rows, 7 columns) |
| `index.html` | Full interactive tutorial webpage |
| `assets/style.css` | Stylesheet for the tutorial page |
| `requirements.txt` | Python dependencies |

---

## Output

Running the script produces:
- Model accuracy comparison (Logistic Regression, Decision Tree, Random Forest)
- Feature importance rankings
- Prediction for a hypothetical election scenario
- **`election_analysis.png`** — 4 charts: scatter plot, histogram, model comparison, feature importance

---

## Libraries Used

```
pandas       — data loading and manipulation
numpy        — numerical operations
scikit-learn — ML models and preprocessing
matplotlib   — charts and visualizations
seaborn      — statistical plots
```

---

## About KKR GenAI Innovations

**KKR GenAI Innovations** provides expert AI, Machine Learning, and Data Science training for students and professionals.

- 🌐 Website: [kkrgenaiinnovations.com](https://kkrgenaiinnovations.com/)
- 𝕏 Twitter: [@kkr_genai_](https://x.com/kkr_genai_)
- 📘 Facebook: [kkrgenaiinnovations](https://www.facebook.com/kkrgenaiinnovations)
- 📸 Instagram: [@kkrgenaiinnovations](https://www.instagram.com/kkrgenaiinnovations/)
- 💼 LinkedIn: [KKR GenAI Innovations](https://www.linkedin.com/company/kkr-genai-innovations/about/)
- 💬 WhatsApp: [+1 470-861-6312](https://wa.me/14708616312)

---

## License

MIT License — free to use for educational purposes.
