# MedNLP Condition Classifier (FastAPI + Tailwind + Vercel)

Production-focused NLP web app for condition classification from patient/drug review text.

## What this app includes

- FastAPI inference backend
- Tailwind CSS frontend UI (production build, no CDN runtime)
- One-command local run script
- Vercel deployment-ready routing

## Local run

1. Install dependencies:

```powershell
pip install -r requirements.txt
```

2. Build frontend CSS once:

```powershell
npm install
npm run build:css
```

3. Start the app (one command):

```powershell
python run_local.py --reload
```

4. Open:

- `http://127.0.0.1:8090/` (UI)
- `http://127.0.0.1:8090/health` (health)

Optional CSS watch mode during UI edits:

```powershell
npm run watch:css
```

## API contract

### POST `/api/predict`

Request body:

```json
{
  "review_text": "My blood pressure is high and I feel dizzy with headaches"
}
```

Response fields:

- `prediction`
- `confidence`
- `model`
- `class_probabilities`
- `recommendations`
- `cleaned_text`

## Deploy to Vercel

1. Install Vercel CLI:

```powershell
npm i -g vercel
```

2. Deploy from project root:

```powershell
vercel
```

3. Production deploy:

```powershell
vercel --prod
```

Vercel configuration is already set in `vercel.json`:

- `/api/*` routes to FastAPI function `api/index.py`
- All other paths serve `public/index.html`

## Notes

- If a trained TF-IDF model exists at `models/saved/tfidf_lr/tfidf_lr.pkl`, it is used.
- Otherwise, the app falls back to a deterministic demo heuristic model.
- This project is educational and not medical advice.
