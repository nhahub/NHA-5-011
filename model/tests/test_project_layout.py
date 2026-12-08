"""Guard the supported web-app layout after retiring the old application."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_retired_ui_and_superseded_lockfiles_are_absent():
    for relative in ("legacy", "model/tests/test_ui.py", "model/tests/test_ui_workflow.py",
                     "package-lock.json", "app/bun.lock", "model/requirements-test.txt"):
        assert not (ROOT / relative).exists(), relative
    assert (ROOT / "app/package-lock.json").is_file()
    assert (ROOT / "app/server.ts").is_file()
    assert (ROOT / "run_app.cmd").is_file()


def test_main_requirements_do_not_install_retired_or_optional_engines():
    names = {
        line.split("==")[0].split(">=")[0].strip().lower()
        for line in (ROOT / "model/requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert not names.intersection({"streamlit", "torch", "pytorch-tabnet",
                                   "matplotlib", "seaborn", "shap", "mlflow", "plotly"})
    assert {"pandas", "numpy", "scikit-learn", "joblib", "openpyxl", "xlrd", "lifetimes", "dill",
            "pytest", "xlwt"} <= names


def test_runtime_requirements_keep_artifact_versions_isolated():
    rf = (ROOT / "model/requirements-rf.txt").read_text(encoding="utf-8")
    dl = (ROOT / "model/requirements-dl.txt").read_text(encoding="utf-8")
    base = (ROOT / "model/requirements.txt").read_text(encoding="utf-8")
    assert "scikit-learn==1.7.2" in rf
    assert "scikit-learn==1.9.1" in dl
    assert "scikit-learn==1.9.0" in base
    assert "torch==2.15.0" in dl
