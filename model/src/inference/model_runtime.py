"""Bounded local JSON transport; never change the app's Python environment."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess


MAX_MESSAGE_BYTES = 16 * 1024 * 1024
WORKER_TIMEOUT_SECONDS = 120


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _validate_response(result: dict, request: dict) -> None:
    if (not isinstance(result, dict) or type(result.get("protocol_version")) is not int
            or result["protocol_version"] != 1 or type(result.get("ok")) is not bool):
        raise ValueError("unexpected response shape/version")
    if not result["ok"]:
        error = result.get("error")
        if not isinstance(error, str) or not error.strip():
            raise ValueError("failure response has no diagnostic")
        raise RuntimeError(f"isolated model unavailable: {error}")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(result.get("model_version", ""))):
        raise ValueError("missing or malformed model version")
    features = result.get("features")
    if (not isinstance(features, list) or not features
            or any(not isinstance(name, str) or not name.strip() for name in features)
            or len(set(features)) != len(features)):
        raise ValueError("missing or malformed feature order")
    warnings = result.get("warnings")
    if not isinstance(warnings, list) or any(not isinstance(item, str) for item in warnings):
        raise ValueError("malformed warning diagnostics")
    if request.get("operation") == "predict":
        predictions = result.get("predictions")
        if (not isinstance(predictions, list) or len(predictions) != len(request["rows"])
                or features != request["columns"]):
            raise ValueError("unexpected prediction shape/feature order")
        for row in predictions:
            probability = row.get("churn_probability") if isinstance(row, dict) else None
            if type(probability) not in (int, float) or not 0 <= probability <= 1:
                raise ValueError("prediction probability must be a number within [0, 1]")


def invoke_model_worker(root: Path, request: dict, *, model_id: str = "deep_learning_ftt") -> dict:
    root = Path(root).resolve()
    runtimes = {"deep_learning_ftt": ".venv-models", "random_forest": ".venv-rf"}
    if model_id not in runtimes:
        raise ValueError("unsupported isolated model")
    interpreter = root / runtimes[model_id] / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not interpreter.is_file():
        raise RuntimeError(f"isolated model interpreter is unavailable: {interpreter}")
    payload = json.dumps({**request, "root": str(root), "model_id": model_id}, allow_nan=False)
    if len(payload.encode("utf-8")) > MAX_MESSAGE_BYTES:
        raise ValueError("isolated model request exceeds the 16 MiB limit")
    worker = Path(__file__).with_name("model_worker.py")
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    try:
        completed = subprocess.run(
            [str(interpreter), "-I", "-B", "-X", "utf8", str(worker)],
            input=payload, capture_output=True, text=True, encoding="utf-8",
            cwd=root, env=env, shell=False, timeout=WORKER_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("isolated model inference timed out (120 seconds)") from exc
    except OSError as exc:
        raise RuntimeError(f"isolated model interpreter could not start: {exc}") from exc
    if completed.returncode:
        detail = (completed.stderr or completed.stdout or "no diagnostic")[-1500:]
        raise RuntimeError(f"isolated model process failed ({completed.returncode}): {detail}")
    try:
        if len(completed.stdout.encode("utf-8")) > MAX_MESSAGE_BYTES:
            raise ValueError("response exceeds 16 MiB")
        result = json.loads(completed.stdout, object_pairs_hook=_unique_object)
        # The decoder accepts NaN/Infinity and overflowing exponents by default.
        # Reject them anywhere in the response, including diagnostic metadata.
        json.dumps(result, allow_nan=False)
        _validate_response(result, request)
    except (ValueError, TypeError, RecursionError) as exc:
        raise RuntimeError(f"isolated model protocol error: {exc}") from exc
    return result
