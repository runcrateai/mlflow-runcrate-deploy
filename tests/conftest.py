"""Shared offline fixtures for mlflow-runcrate-deploy tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def sample_model_dir(tmp_path: Path) -> Path:
    """Create a minimal valid MLflow model directory on disk."""
    model_dir = tmp_path / "sample_model"
    model_dir.mkdir()
    (model_dir / "MLmodel").write_text(
        "artifact_path: model\n"
        "flavors:\n"
        "  python_function:\n"
        "    loader_module: mlflow.sklearn\n"
        "    python_version: 3.11.0\n",
        encoding="utf-8",
    )
    (model_dir / "requirements.txt").write_text("scikit-learn==1.5.2\n", encoding="utf-8")
    (model_dir / "model.pkl").write_bytes(b"fake-model-weights-0123456789")
    return model_dir
