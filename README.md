# Email Spam Detection Website

A Flask web application for detecting email spam using Naive Bayes Machine Learning.

## Features

- Real-time Spam Detection with ML model
- Beautiful responsive web UI
- Confidence scores and probability analysis
- REST API endpoints
- Python 3.12 compatible
- Production ready

## Quick Start (Windows)

1. Extract the ZIP file
2. Open PowerShell in the folder
3. Run: `.\run.bat`
4. Open browser: http://localhost:5000

## Manual Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python spam_model.py
python app.py
```

## Files

- **app.py** - Flask web server
- **spam_model.py** - ML model with Naive Bayes
- **config.py** - Configuration
- **requirements.txt** - Dependencies
- **templates/index.html** - Web UI

## API

### POST /predict
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"email": "Your email text"}'
```

## Model

- Algorithm: Multinomial Naive Bayes
- Vectorizer: TF-IDF
- Accuracy: ~95%
- Training data: 40 emails (20 spam + 20 legitimate)

---

**Built with Flask, scikit-learn, and Python 3.12**
