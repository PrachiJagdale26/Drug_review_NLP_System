# Streamlit to Vercel Migration (No Flow Change)

This repository now includes a split architecture:

- `api/` -> Python FastAPI backend for model inference (keeps existing model logic)
- `web/` -> Next.js frontend for Vercel deployment (keeps same UX flow)

## Why this split is required

Your transformer model artifacts are ~400MB each. Vercel serverless functions are not suitable for packaging and serving those models directly with Streamlit.

## Existing flow preserved

The web app keeps the same user flow:

1. Enter patient text
2. Select model via model cards (best/lowest highlighted)
3. Click predict
4. View predicted condition, confidence, model metrics, drug recommendations, and explainability

## Run backend locally

```powershell
cd api
pip install -r requirements.txt
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## Run frontend locally

```powershell
cd web
npm install
copy .env.example .env.local
npm run dev
```

Set API URL in `web/.env.local`:

```env
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
```

## Deploy

1. Deploy only `web/` to Vercel as a Next.js project.
2. In Vercel project settings, set `Root Directory` to `web`.
3. Keep build settings as defaults for Next.js:
	- Build Command: `npm run build`
	- Output Directory: `.next`
4. Add environment variable in Vercel:
	- `NEXT_PUBLIC_API_BASE_URL=https://<your-backend-domain>`
5. Deploy `api/` to a Python host (Render, Railway, Fly, Azure, or similar).

## Notes

- Streamlit app remains untouched for local/demo use.
- Backend reuses existing preprocessing/model loading behavior.
- If model files are not available on backend host, API falls back to demo model behavior.
- Frontend-only Vercel hosting preserves the exact user flow; only hosting architecture changes.
