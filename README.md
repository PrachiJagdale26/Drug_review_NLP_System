# MedNLP Condition Classifier

Clean local project for condition classification from patient/drug review text.

## Project structure

- `frontend/` - React source UI
- `backend/` - FastAPI backend (`backend/index.py`)
- `public/` - built static UI assets served by backend
- `models/saved/` - trained model artifacts (kept intact)
- `data/` - source datasets (kept intact)

## Run locally

1. Install Python deps:

```powershell
pip install -r requirements.txt
```

2. Build frontend assets:

```powershell
npm install
npm run build
```

3. Start backend server:

```powershell
python run_local.py --reload
```

4. Open:

- `http://127.0.0.1:8090/`
- `http://127.0.0.1:8090/health`

## API

### POST `/api/predict`

Request:

```json
{
  "review_text": "My blood pressure is high and I feel dizzy with headaches"
}
```

Response includes:

- `prediction`
- `confidence`
- `model`
- `class_probabilities`
- `recommendations`
- `cleaned_text`

## Notes

- Inference is trained-model only and uses `models/saved/tfidf_lr/tfidf_lr.pkl`.
- If the trained model is missing or fails to load, prediction endpoints return `503`.
- This project is educational and not medical advice.


<!-- python run_local.py --host 127.0.0.1 --port 8091
.\.venv-1\Scripts\Activate.ps1 -->