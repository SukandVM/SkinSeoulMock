# SkinSeoul — Smart Skincare Recommender

A Flask app that ranks skincare products by a views/sales score, lets you pin
("override") products, and uses an AI agent (smolagents + HuggingFace inference)
to filter and re-rank the catalog from a natural-language prompt.

## Stack

- **Backend:** Flask, pandas, gunicorn
- **AI:** [smolagents](https://github.com/huggingface/smolagents) `CodeAgent` on HuggingFace serverless inference
- **Frontend:** single-page `templates/index.html` (no build step)
- **Data:** `Mock_Skincare_Dataset - Data.csv` (100 products)

## Local development

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then add your HF_TOKEN
python app.py             # http://localhost:5000
```

## Environment variables

| Variable | Required | Purpose |
|---|---|---|
| `HF_TOKEN` | Yes (for AI features) | HuggingFace access token — <https://huggingface.co/settings/tokens> (read permission is enough) |
| `HF_MODEL_ID` | No | Model for the agent (default `Qwen/Qwen2.5-Coder-32B-Instruct`) |
| `PORT` | No | Port for local runs (default `5000`; Render sets this automatically) |
| `FLASK_DEBUG` | No | `1` enables Flask debug mode (local only) |
| `SECRET_KEY` | No | Flask secret key; set in production |

## API

| Method | Route | Description |
|---|---|---|
| `GET` | `/` | Web UI |
| `GET` | `/health` | Health check (Render) |
| `GET` | `/recommendations?top_n=5&sort=score` | Ranked products (`sort`: `score` \| `views` \| `sales`) |
| `POST` | `/ai-recommendations` | `{ "prompt": "top 5 Tier A products" }` → full product records |
| `POST` | `/override` | `{ "product_name": "..." }` pin a product to the top |
| `GET` | `/overrides` | List pinned products |
| `POST` | `/reset` | Clear all pins |

## Deploying to Render

1. Push this repository to GitHub (the venv folders are `.gitignore`d).
2. On Render: **New + → Blueprint** → select the repository. Render reads `render.yaml`.
3. When prompted, set **`HF_TOKEN`** (sync: false in the blueprint).
4. Deploy. The service is exposed publicly; health checks hit `/health`.

Notes:

- **Start command:** `gunicorn --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT app:app`
  (`--timeout 120` accommodates slow cold calls to HuggingFace inference).
- **Single worker** keeps in-memory overrides consistent across requests.
- **Overrides are in-memory + logged** to `logs/overrides.log`. Render's disk is
  ephemeral, so pins reset on redeploy/restart (acceptable for this use case).
- **Free plan:** services spin down after inactivity — the first request after
  idle takes ~30–60 s to wake up. AI calls can additionally take up to ~1 min.
- If AI calls return a billing/402 error, enable HF Inference credits or change
  `HF_MODEL_ID` to a model available to your account.

## Security notes

- No secrets live in the repo — configure tokens via environment variables.
- AI-generated code is **never executed** by the server; the result list is
  extracted with `ast.literal_eval` (see `extract_result_list` in `app.py`).
- All dynamic values rendered into the DOM are HTML-escaped client-side.
