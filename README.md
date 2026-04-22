# Movie Recommendation System
## Project Overview
A content-based movie recommendation system that suggests similar movies based on genre and description.
## Live Demo
Run locally: `python app.py` then open `http://localhost:5000`
## Tech Stack
- Python, Flask (Backend)
- HTML, CSS (Frontend)
- Scikit-learn, TF-IDF, Cosine Similarity (ML)
## Features
- Select any movie from dropdown
- Get 5 similar movie recommendations
- Shows genre, rating, and match percentage
- 40+ movies in database
## Model Performance
| Metric | Value |
|--------|-------|
| Algorithm | TF-IDF Vectorizer + Cosine Similarity |
| Recommendation Type | Content-Based Filtering |
| Dataset Size | 40 movies |
| Features Used | Genre + Description |
| Similarity Metric | Cosine Similarity |
| Vectorizer | TF-IDF (max_features=5000, stop_words='english') |
## How to Run
```bash
pip install -r requirements.txt
python train_model.py
python app.py
