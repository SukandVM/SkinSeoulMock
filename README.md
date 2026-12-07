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
| `HF_MODEL_ID` | No | Primary model for the agent (default `Qwen/Qwen3-32B`) |
| `HF_MODEL_FALLBACKS` | No | Comma-separated fallback models tried if the primary has no provider or fails (default: `Qwen/Qwen3-Coder-Next`, `Qwen/Qwen2.5-72B-Instruct`, `Qwen/Qwen3-30B-A3B-Instruct-2507`) |
| `HF_PROVIDER` | No | Pin a specific inference provider (e.g. `deepinfra`); default is HF auto-selection |
| `HF_TIMEOUT` | No | Per-request model timeout in seconds (default `60`) |
| `PORT` | No | Port for local runs (default `5000`; Render sets this automatically) |
| `FLASK_DEBUG` | No | `1` enables Flask debug mode (local only) |
| `SECRET_KEY` | No | Flask secret key; set in production |

## API

| Method | Route | Description |
|---|---|---|
| `GET` | `/` | Web UI |
| `GET` | `/health` | Health check (Render) |
| `GET` | `/ai-status` | AI diagnostics: token presence, candidate models + their providers, last run result |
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

- **Start command:** `gunicorn --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:$PORT app:app`
  (`--timeout 180` leaves room for the model fallback chain; HF requests time out at `HF_TIMEOUT`, default 60 s).
- **Single worker** keeps in-memory overrides consistent across requests.
- **Overrides are in-memory + logged** to `logs/overrides.log`. Render's disk is
  ephemeral, so pins reset on redeploy/restart (acceptable for this use case).
- **Free plan:** services spin down after inactivity — the first request after
  idle takes ~30–60 s to wake up. AI calls can additionally take up to ~1 min.
- If AI calls return a billing/402 error, enable HF Inference credits or change
  `HF_MODEL_ID` to a model available to your account.

## Troubleshooting the AI endpoint

**Step 1 — check status:**

```bash
curl https://<your-app>.onrender.com/ai-status
```

It returns `token_configured`, every candidate model with its provider list, and
the result of the last AI run. A candidate with `"providers": []` will be skipped.

**Step 2 — interpret common errors:**

| Symptom | Cause | Fix |
|---|---|---|
| `no inference provider available` / `No candidate model has an available inference provider` | The model id has `inferenceProviderMapping: []` on HF — providers change over time | Pick a model that has providers: `curl https://huggingface.co/api/models/<model>?expand=inferenceProviderMapping` |
| `401 ... rejected the token` | Invalid/revoked `HF_TOKEN` | Create a new token, update the Render env var |
| `403 ... lacks Inference Providers permission` | Fine-grained token without inference scope | Recreate the token with **Make inference** permission |
| `402 ... requires payment/billing` | The chosen provider requires credits | Enable HF Inference credits or set `HF_MODEL_ID` to a model on another provider |
| `No HuggingFace token configured` | `HF_TOKEN` missing in the environment | Set it in Render → Environment (or `.env` locally) |

**Step 3 — logs:** every AI failure is logged server-side with a full traceback
(`AI agent failure: ...`). On Render: **Logs → Live Tail** or the deploy log.

## Security notes

- No secrets live in the repo — configure tokens via environment variables.
- AI-generated code is **never executed** by the server; the result list is
  extracted with `ast.literal_eval` (see `extract_result_list` in `agent_runner.py`).
- All dynamic values rendered into the DOM are HTML-escaped client-side.
