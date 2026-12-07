import ast
import os
import re
import time
from typing import NamedTuple

import pandas as pd
from huggingface_hub import HfApi, get_token
from smolagents import CodeAgent, InferenceClientModel

DEFAULT_MODEL_ID = "Qwen/Qwen3-32B"
DEFAULT_FALLBACK_IDS = [
    "Qwen/Qwen3-Coder-Next",
    "Qwen/Qwen2.5-72B-Instruct",
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
]
# Per-request HF timeout. Kept below gunicorn's 180s so the fallback chain
# (multiple candidates) still finishes inside one worker cycle.
MODEL_TIMEOUT = int(os.environ.get("HF_TIMEOUT", "60"))

_MAPPING_TTL_SECONDS = 300
_mapping_cache: dict[str, tuple[float, list[str] | None]] = {}

LAST_RUN: dict = {"model": None, "ok": None, "error": None, "last_code": None, "attempts": []}


class AgentError(RuntimeError):
    """Raised when no candidate model could produce a usable response."""


class InvalidAgentCodeError(ValueError):
    """Raised when model output is not a safe `result = [...]` literal."""


class AgentResult(NamedTuple):
    names: list[str]
    code: str
    model: str


def get_model_candidates() -> list[str]:
    requested = os.environ.get("HF_MODEL_ID", DEFAULT_MODEL_ID).strip()
    fallbacks_raw = os.environ.get("HF_MODEL_FALLBACKS", "").strip()
    fallbacks = (
        [part.strip() for part in fallbacks_raw.split(",") if part.strip()]
        if fallbacks_raw
        else list(DEFAULT_FALLBACK_IDS)
    )
    candidates = []
    for model_id in [requested, *fallbacks]:
        if model_id and model_id not in candidates:
            candidates.append(model_id)
    return candidates


def get_providers(model_id: str) -> list[str] | None:
    """Provider names serving this model, or None if the check itself failed.

    Cached for 5 minutes so the fallback loop and /ai-status don't hammer the API.
    """
    now = time.time()
    hit = _mapping_cache.get(model_id)
    if hit is not None and now - hit[0] < _MAPPING_TTL_SECONDS:
        return hit[1]

    try:
        info = HfApi().model_info(model_id, expand=["inferenceProviderMapping"])
        mapping = info.inference_provider_mapping
        providers = [] if mapping is None else sorted({m.provider for m in mapping})
    except Exception:
        # Unknown availability: cache the uncertainty briefly, caller decides.
        providers = None
    _mapping_cache[model_id] = (now, providers)
    return providers


def describe_candidates() -> list[dict]:
    out = []
    for model_id in get_model_candidates():
        providers = get_providers(model_id)
        out.append({
            "model": model_id,
            "providers": providers if providers is not None else [],
            "provider_count": len(providers) if providers is not None else None,
            "available": bool(providers) if providers is not None else None,
        })
    return out


def _friendly_error(exc: Exception, model_id: str) -> str:
    text = str(exc).strip()
    lowered = text.lower()

    if isinstance(exc, StopIteration) or not text:
        return (
            f"{model_id}: no inference provider available "
            "(HuggingFace returned an empty provider list for this model)."
        )
    if "401" in text or "unauthorized" in lowered or "invalid username" in lowered:
        return f"{model_id}: HuggingFace rejected the token (401). Check that HF_TOKEN is valid."
    if "402" in text or "payment" in lowered or "billing" in lowered or "credit" in lowered:
        return (
            f"{model_id}: the endpoint requires payment/billing (402). "
            "Enable HF Inference credits or pick another model via HF_MODEL_ID."
        )
    if "403" in text or "forbidden" in lowered or "permission" in lowered:
        return (
            f"{model_id}: token lacks Inference Providers permission (403). "
            "Use a token with inference access."
        )
    if "429" in text or "rate limit" in lowered:
        return f"{model_id}: HuggingFace rate limit hit (429). Please retry in a few seconds."
    if "timeout" in lowered or "timed out" in lowered or "503" in text:
        return f"{model_id}: the model endpoint timed out. Please retry shortly."
    if "connection" in lowered:
        return f"{model_id}: could not reach the inference endpoint. Please retry shortly."
    return f"{model_id}: AI model call failed: {text} ({type(exc).__name__})"


def _build_context(user_prompt, dataframe: pd.DataFrame) -> str:
    dataset_csv = dataframe.to_csv(index=False)
    return f"""You are a Python assistant working with a pandas DataFrame named `df`.

It contains skincare product information with these columns:

- 'Product Name'
- 'Brand'
- 'Brand Tier' (A, B, or C)
- 'Price (USD)'
- 'COGS (USD)'
- 'Days of Inventory'
- 'Units in Stock'
- 'Views Last Month'
- 'Volume Sold Last Month'

Full dataset (CSV, given to `df` when your code runs):

{dataset_csv}

TASK:
Write Python code that defines a variable named `result`, a list of product names selected according to this instruction:

"{user_prompt}"

The DataFrame `df` is already available in your environment, so you may filter or sort it.

IMPORTANT:
- Return ONLY executable Python code - no markdown, no <code> tags, no explanation.
- Your code MUST define `result` as a plain list literal of strings, e.g. result = ['Product A', 'Product B'].
- Every name in `result` must match a value from the 'Product Name' column exactly.
- If the instruction asks to sort or rank, order `result` from best to worst."""


def strip_markdown_fences(code: str) -> str:
    code = code.strip()
    fence = re.sub(r"^```(?:python)?\s*|\s*```$", "", code, flags=re.MULTILINE).strip()
    return fence if fence else code


def extract_result_list(code: str) -> list[str]:
    """Safely extract `result = [...]` from model output using the AST.

    The code is never executed: only a top-level assignment whose value is a
    plain list literal of strings is accepted.
    """
    if not code or not code.strip():
        raise InvalidAgentCodeError("The model returned no code.")

    code = strip_markdown_fences(code)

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

    # Models sometimes return a bare list literal instead of an assignment.
    try:
        value = ast.literal_eval(code)
    except (ValueError, TypeError, SyntaxError):
        value = None
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value

    raise InvalidAgentCodeError("No `result = [...]` assignment found in the model output.")


def run_agent_prompt(user_prompt, dataframe) -> AgentResult:
    if not get_token():
        raise AgentError("No HuggingFace token configured. Set the HF_TOKEN environment variable.")

    candidates = get_model_candidates()
    provider = os.environ.get("HF_PROVIDER") or None

    attempts: list[dict] = []
    last_error: str | None = None
    last_code: str | None = None

    for model_id in candidates:
        providers = get_providers(model_id)
        if providers is not None and not providers:
            attempts.append({"model": model_id, "status": "no_provider"})
            continue

        try:
            context = _build_context(user_prompt, dataframe)
            model = InferenceClientModel(
                model_id=model_id,
                provider=provider,
                timeout=MODEL_TIMEOUT,
            )
            agent = CodeAgent(
                tools=[],
                model=model,
                additional_authorized_imports=["pandas", "numpy"],
                max_steps=4,
            )
            # Expose the real DataFrame inside the agent's sandbox so generated
            # code can filter/sort it. The result we accept is later validated
            # with ast.literal_eval, never exec()'d by our server.
            agent.state = {"df": dataframe.copy()}

            output = agent.run(context)
            code = strip_markdown_fences(str(output))
            last_code = code
            names = extract_result_list(code)

            attempts.append({"model": model_id, "status": "ok"})
            LAST_RUN.update(
                model=model_id,
                ok=True,
                error=None,
                last_code=code,
                attempts=attempts,
                at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            return AgentResult(names=names, code=code, model=model_id)

        except InvalidAgentCodeError as exc:
            last_error = f"{model_id}: unusable output - {exc}"
            attempts.append({"model": model_id, "status": "bad_output", "error": str(exc)})
        except Exception as exc:
            last_error = _friendly_error(exc, model_id)
            attempts.append({"model": model_id, "status": "error", "error": last_error})

    skipped = [a["model"] for a in attempts if a["status"] == "no_provider"]
    attempted = [a for a in attempts if a["status"] != "no_provider"]

    if skipped and not attempted:
        message = (
            "No candidate model has an available inference provider: "
            + ", ".join(skipped)
            + ". Set HF_MODEL_ID / HF_MODEL_FALLBACKS to models that list providers at "
            "https://huggingface.co/api/models/<model>?expand=inferenceProviderMapping"
        )
    elif last_error:
        message = last_error
        if skipped:
            message += f" (also skipped, no provider: {', '.join(skipped)})"
    else:
        message = "The AI did not return a usable result from any candidate model."

    LAST_RUN.update(
        model=None,
        ok=False,
        error=message,
        last_code=last_code,
        attempts=attempts,
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    raise AgentError(message)
