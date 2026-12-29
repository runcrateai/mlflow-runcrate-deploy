"""Real MLflow entry-point discovery and plugin-contract tests."""

from __future__ import annotations

import inspect

from mlflow.deployments import BaseDeploymentClient, get_deploy_client
from mlflow.deployments.interface import _target_help
from mlflow.deployments.plugin_manager import DeploymentPlugins

from mlflow_runcrate import deployment as deployment_mod
from mlflow_runcrate.deployment import RuncrateDeploymentClient


def test_mlflow_plugin_manager_discovers_runcrate() -> None:
    plugins = DeploymentPlugins()  # type: ignore[no-untyped-call]
    loaded = plugins["runcrate"]
    assert loaded is deployment_mod

    # MLflow requires strictly ONE BaseDeploymentClient subclass in the entry-point module.
    subclasses = [
        obj
        for _, obj in inspect.getmembers(loaded, inspect.isclass)
        if issubclass(obj, BaseDeploymentClient) and obj is not BaseDeploymentClient
    ]
    assert subclasses == [RuncrateDeploymentClient]
    assert callable(getattr(loaded, "target_help", None))
    assert callable(getattr(loaded, "run_local", None))


def test_get_deploy_client_resolves_runcrate_uris() -> None:
    client = get_deploy_client("runcrate")  # type: ignore[no-untyped-call]
    assert isinstance(client, RuncrateDeploymentClient)
    assert client.default_region is None

    regional = get_deploy_client("runcrate:/us-east")  # type: ignore[no-untyped-call]
    assert isinstance(regional, RuncrateDeploymentClient)
    assert regional.default_region == "us-east"


def test_mlflow_target_help_hook() -> None:
    text = _target_help("runcrate")  # type: ignore[no-untyped-call]
    assert "runcrate:/<region>" in text
    assert "RUNCRATE_API_KEY" in text
