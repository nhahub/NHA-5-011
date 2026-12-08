"""Two classifier choices. Settings are saved only by an explicit user action."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

from src.integration.workflow import CHURN_IDS, MODEL_IDS, MODEL_LABELS

MODEL_ROLE_CLASSIFIER = "classifier"
MODEL_ROLE_SEGMENTATION = "segmentation"
MODEL_ROLE_PORTFOLIO = "portfolio_sidecar"
DEFAULT_PRIMARY_MODEL = "random_forest"
MODEL_ROLES = {**{key: MODEL_ROLE_CLASSIFIER for key in CHURN_IDS},
               "kmeans": MODEL_ROLE_SEGMENTATION, "bgnbd_improved": MODEL_ROLE_PORTFOLIO}


def role_for_model(model_id):
    return MODEL_ROLES.get(str(model_id))


def primary_model_options(statuses):
    return [{**row, "label": MODEL_LABELS[row["model_id"]], "available": row["status"] == "available"}
            for row in statuses if row["model_id"] in CHURN_IDS]


@dataclass
class WorkspaceSettings:
    primary_churn_model: str = DEFAULT_PRIMARY_MODEL


def _path():
    return Path(os.environ.get("CIRP_SETTINGS_PATH") or Path(__file__).resolve().parents[2] / "workspace-settings.json")


def load_settings(statuses=(), db_path=None):
    try:
        selected = json.loads(_path().read_text(encoding="utf-8"))["primary_churn_model"]
        if selected not in CHURN_IDS:
            selected = DEFAULT_PRIMARY_MODEL
    except (FileNotFoundError, KeyError, ValueError, TypeError):
        selected = DEFAULT_PRIMARY_MODEL
    return WorkspaceSettings(selected)


def save_settings(settings, db_path=None):
    if settings.primary_churn_model not in CHURN_IDS:
        raise ValueError("Choose a registered primary churn model.")
    destination = _path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                      prefix=".cirp-settings-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump({"primary_churn_model": settings.primary_churn_model}, stream)
    try:
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
