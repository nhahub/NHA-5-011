"""One request per process, using each artifact's compatible CPU runtime."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sys
import warnings


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.inference.model_runtime import MAX_MESSAGE_BYTES

    try:
        raw = sys.stdin.buffer.read(MAX_MESSAGE_BYTES + 1)
        if len(raw) > MAX_MESSAGE_BYTES:
            raise ValueError("model request exceeds 16 MiB")
        request = json.loads(raw)
        if not isinstance(request, dict) or request.get("operation") not in {"status", "predict"}:
            raise ValueError("unsupported model operation")
        with contextlib.redirect_stdout(sys.stderr), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import pandas as pd
            model_id = request.get("model_id", "deep_learning_ftt")
            if model_id == "random_forest":
                from src.inference.adapters.random_forest import RandomForestAdapter
                adapter = RandomForestAdapter(Path(request["root"]), allow_isolated=False)
            elif model_id == "deep_learning_ftt":
                from src.inference.adapters.deep_learning import DeepLearningAdapter
                adapter = DeepLearningAdapter(Path(request["root"]), allow_isolated=False)
            else:
                raise ValueError("unsupported isolated model")
            if adapter.status != "available":
                raise RuntimeError(adapter.error or "model unavailable")
            result = {"model_version": adapter.version, "features": adapter.features, "threshold": adapter.threshold}
            if request["operation"] == "predict":
                if request.get("model_version") != adapter.version:
                    raise ValueError("model artifacts changed after readiness check; reload the model registry")
                frame = pd.DataFrame(request["rows"], columns=request["columns"])
                result["predictions"] = adapter.predict_many(frame, 90).to_dict("records")
            result["warnings"] = sorted({str(item.message) for item in caught}
                                        | ({adapter.warning} if adapter.warning else set()))
        response = {"protocol_version": 1, "ok": True, **result}
    except Exception as exc:
        response = {"protocol_version": 1, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(response, allow_nan=False))


if __name__ == "__main__":
    main()
