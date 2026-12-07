import ast
import datetime
import os
import re
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request
from huggingface_hub import get_token

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from agent_runner import AgentError, run_agent_prompt

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Mock_Skincare_Dataset - Data.csv"
LOG_DIR = BASE_DIR / "logs"

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-change-me")

data = pd.read_csv(DATA_PATH)

manual_overrides = set()

MAX_PROMPT_CHARS = 500
MAX_TOP_N = 50
VALID_SORTS = {"score", "views", "sales"}


class InvalidAgentCodeError(ValueError):
    """Raised when agent-generated code is not a safe `result = [...]` literal."""


def compute_scores(df):
    df = df.copy()
    df["score"] = df["Views Last Month"] * 0.3 + df["Volume Sold Last Month"] * 1.5
    return df


def get_ranked_products(top_n=5, sort_by="score"):
    df = compute_scores(data)

    order_key = {
        "views": "Views Last Month",
        "sales": "Volume Sold Last Month",
    }.get(sort_by, "score")

    override_df = df[df["Product Name"].isin(manual_overrides)].copy()
    override_df["score"] = 9999

    remaining_df = df[~df["Product Name"].isin(manual_overrides)].copy()
    remaining_df = remaining_df.sort_values(by=order_key, ascending=False)

    combined_df = pd.concat([override_df, remaining_df])
    combined_df = combined_df.drop_duplicates(subset="Product Name", keep="first")

    return combined_df.head(top_n).to_dict(orient="records")


def _strip_markdown_fences(code):
    code = code.strip()
    fence = re.sub(r"^```(?:python)?\s*|\s*```$", "", code, flags=re.MULTILINE).strip()
    return fence if fence else code


def extract_result_list(code):
    """Safely extract `result = [...]` from agent output using the AST.

    The code is never executed: only a top-level assignment whose value is a
    plain list literal of strings is accepted.
    """
    if not code or not code.strip():
        raise InvalidAgentCodeError("The model returned no code.")

    code = _strip_markdown_fences(code)

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise InvalidAgentCodeError(f"Generated code is not valid Python: {exc.msg}") from exc

    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign):
            continue
        targets = stmt.targets
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            continue
        if targets[0].id != "result":
            continue
        try:
            value = ast.literal_eval(stmt.value)
        except (ValueError, TypeError, SyntaxError) as exc:
            raise InvalidAgentCodeError(
                "`result` must be a plain list literal, e.g. result = ['Product A']"
            ) from exc
        if not isinstance(value, list):
            raise InvalidAgentCodeError("`result` must be a list.")
        if not all(isinstance(item, str) for item in value):
            raise InvalidAgentCodeError("`result` must contain only product name strings.")
        return value

    # The agent sometimes returns a bare list literal instead of an assignment.
    try:
        value = ast.literal_eval(code)
    except (ValueError, TypeError, SyntaxError):
        value = None
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value

    raise InvalidAgentCodeError("No `result = [...]` assignment found in the model output.")


def lookup_products(names):
    """Join AI-returned product names against the dataset, preserving order."""
    known = {row["Product Name"]: row for row in data.to_dict(orient="records")}
    records, seen, missing = [], set(), []
    for name in names:
        name = str(name).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in known:
            records.append(known[name])
        else:
            missing.append(name)
    return records[:MAX_TOP_N], missing


def _log_override(name):
    LOG_DIR.mkdir(exist_ok=True)
    with open(LOG_DIR / "overrides.log", "a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now().isoformat()} - OVERRIDE: {name}\n")


# Page routes
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/recommendations", methods=["GET"])
def recommendations():
    try:
        top_n = int(request.args.get("top_n", 5))
    except (TypeError, ValueError):
        return jsonify({"error": "top_n must be an integer"}), 400

    top_n = max(1, min(top_n, MAX_TOP_N))
    sort_by = request.args.get("sort", "score")
    if sort_by not in VALID_SORTS:
        return jsonify({"error": f"sort must be one of: {', '.join(sorted(VALID_SORTS))}"}), 400

    return jsonify(get_ranked_products(top_n, sort_by))


@app.route("/ai-recommendations", methods=["POST"])
def ai_recommend():
    payload = request.get_json(silent=True) or {}
    prompt = payload.get("prompt")

    if not isinstance(prompt, str) or not prompt.strip():
        return jsonify({"error": "A non-empty 'prompt' field is required."}), 400
    prompt = prompt.strip()
    if len(prompt) > MAX_PROMPT_CHARS:
        return jsonify({"error": f"Prompt must be {MAX_PROMPT_CHARS} characters or fewer."}), 400

    code = None
    if not get_token():
        return jsonify({
            "error": "No HuggingFace token configured. Set the HF_TOKEN environment variable.",
            "code": "No code generated",
        }), 502

    try:
        code = run_agent_prompt(prompt, data)
        names = extract_result_list(code)
        records, missing = lookup_products(names)

        if not records:
            return jsonify({
                "error": "The AI returned no products that match the dataset.",
                "code": code,
                "unmatched": missing,
            }), 422

        return jsonify(records)

    except AgentError as exc:
        return jsonify({"error": str(exc), "code": code or "No code generated"}), 502
    except InvalidAgentCodeError as exc:
        return jsonify({"error": str(exc), "code": code or "No code generated"}), 422
    except Exception as exc:
        app.logger.exception("Unexpected error in /ai-recommendations")
        return jsonify({"error": f"Unexpected server error: {exc}", "code": code or "No code generated"}), 500


@app.route("/override", methods=["POST"])
def override_add():
    payload = request.get_json(silent=True) or {}
    name = payload.get("product_name")
    if isinstance(name, str) and name in set(data["Product Name"].values):
        manual_overrides.add(name)
        _log_override(name)
        return jsonify({"status": "override added", "product_name": name})
    return jsonify({"status": "error", "message": "Invalid product name"}), 400


@app.route("/overrides", methods=["GET"])
def list_overrides():
    return jsonify(list(manual_overrides))


@app.route("/reset", methods=["POST"])
def reset_overrides():
    manual_overrides.clear()
    return jsonify({"status": "overrides cleared"})


@app.errorhandler(404)
def not_found(_error):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def server_error(_error):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=debug)
