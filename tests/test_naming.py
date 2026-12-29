"""Tests for collision-safe MLflow deployment naming on Runcrate."""

from __future__ import annotations

import pytest

from mlflow_runcrate.naming import (
    build_instance_name,
    parse_instance_name,
    validate_deployment_name,
)


def test_validate_deployment_name_accepts_valid_names() -> None:
    assert validate_deployment_name("fraud-classifier") == "fraud-classifier"
    assert validate_deployment_name("Model_v2") == "Model_v2"
    assert validate_deployment_name("a") == "a"
    assert validate_deployment_name("a" * 48) == "a" * 48


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "-leading",
        "_leading",
        "trailing-",
        "double--hyphen",
        "has space",
        "path/traversal",
        "semi;colon",
        "dot.name",
        "trailing\n",
        "a" * 49,
    ],
)
def test_validate_deployment_name_rejects_invalid_names(bad_name: str) -> None:
    with pytest.raises(ValueError):
        validate_deployment_name(bad_name)


def test_build_and_parse_versioned_instance_name_round_trip() -> None:
    inst_name = build_instance_name("fraud_v1", generation="a1b2c3d4")
    assert inst_name == "mlflow-fraud_v1--a1b2c3d4"
    parsed = parse_instance_name(inst_name)
    assert parsed is not None
    assert parsed.deployment_name == "fraud_v1"
    assert parsed.generation == "a1b2c3d4"


def test_build_instance_name_generates_unique_hex_generation() -> None:
    first = build_instance_name("demo")
    second = build_instance_name("demo")
    assert first.startswith("mlflow-demo--")
    assert second.startswith("mlflow-demo--")
    assert len(first.split("--")[1]) == 8
    assert first != second


def test_build_instance_name_rejects_bad_generation() -> None:
    with pytest.raises(ValueError):
        build_instance_name("demo", generation="NOTHEX!!")


def test_parse_instance_name_ignores_non_plugin_mlflow_instances() -> None:
    # Unversioned names like mlflow-server must never be matched or deleted.
    assert parse_instance_name("mlflow-server") is None
    assert parse_instance_name("mlflow-tracking") is None
    assert parse_instance_name("ray-cluster-head") is None
    assert parse_instance_name("mlflow-") is None
    assert parse_instance_name("mlflow-bad--nothex") is None
    assert parse_instance_name("mlflow-bad-") is None
    assert parse_instance_name("mlflow-demo--a1b2c3d4\n") is None
