import os
import re

import pandas as pd
from huggingface_hub import get_token
from smolagents import CodeAgent, InferenceClientModel

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-32B-Instruct"


class AgentError(RuntimeError):
    """Raised when the AI agent cannot produce a usable response."""


def _friendly_error(exc):
    text = str(exc)
    lowered = text.lower()
    if "401" in text or "unauthorized" in lowered or "invalid token" in lowered:
        return "HuggingFace rejected the token (401). Check that HF_TOKEN is valid."
    if "402" in text or "payment" in lowered or "billing" in lowered or "credit" in lowered:
        return "The HuggingFace endpoint requires payment/billing (402). Enable HF Inference credits or switch models via HF_MODEL_ID."
    if "429" in text or "rate limit" in lowered:
        return "HuggingFace rate limit hit (429). Please retry in a few seconds."
    if "timeout" in lowered or "timed out" in lowered or "503" in text:
        return "The model endpoint timed out. Please retry shortly."
    if "connection" in lowered or "connectionerror" in lowered:
        return "Could not reach the HuggingFace inference endpoint. Please retry shortly."
    return f"AI model call failed: {text}"


def _build_context(user_prompt, dataframe: pd.DataFrame):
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


def run_agent_prompt(user_prompt, dataframe):
    if not get_token():
        raise AgentError("No HuggingFace token configured. Set the HF_TOKEN environment variable.")

    model_id = os.environ.get("HF_MODEL_ID", DEFAULT_MODEL_ID)

    try:
        model = InferenceClientModel(model_id=model_id)
    except Exception as exc:
        raise AgentError(_friendly_error(exc)) from exc

    agent = CodeAgent(
        tools=[],
        model=model,
        additional_authorized_imports=["pandas", "numpy"],
        max_steps=4,
    )
    # Expose the real DataFrame inside the agent's Python sandbox so the
    # generated code can filter/sort it. The result we accept is later
    # validated with ast.literal_eval, never exec()'d by our server.
    agent.state = {"df": dataframe.copy()}

    context = _build_context(user_prompt, dataframe)

    try:
        output = agent.run(context)
    except Exception as exc:
        raise AgentError(_friendly_error(exc)) from exc

    return _strip_code(str(output))


def _strip_code(text):
    text = text.strip()
    text = re.sub(r"^```(?:python)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()
