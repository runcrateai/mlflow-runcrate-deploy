"""End-to-end offline lifecycle tests for RuncrateDeploymentClient."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests
from mlflow.deployments import PredictionsResponse
from mlflow.exceptions import MlflowException

from mlflow_runcrate.client import DeleteResult, RuncrateAPIError
from mlflow_runcrate.deployment import RuncrateDeploymentClient, run_local, target_help


class FakeRuncrateClient:
    """In-memory Runcrate API double for deterministic offline lifecycle tests."""

    def __init__(self) -> None:
        self.instances: dict[str, dict[str, Any]] = {}
        self.links: dict[str, list[dict[str, Any]]] = {}
        self.uploads: list[tuple[str, str, int]] = []
        self.created_payloads: list[dict[str, Any]] = []
        self.deleted_ids: list[str] = []
        self.offers: list[dict[str, Any]] = [
            {
                "id": "l40s-vm-1",
                "gpu_type": "L40S",
                "gpu_count": 1,
                "deployment_type": "vm",
                "port_mapped": False,
                "hourly_rate": 1.15,
                "cpu_cores": 8,
                "memory_gb": 32,
                "storage_gb": 100,
            }
        ]
        self.next_seq = 1
        self.status_sequence: dict[str, list[str]] = {}
        self.paid_window_ids: set[str] = set()
        self.fail_on_create_link = False

    def close(self) -> None:
        pass

    def list_instances(self, *, search: str | None = None) -> list[dict[str, Any]]:
        out = []
        for inst in self.instances.values():
            if search and search not in str(inst.get("name", "")):
                continue
            out.append(dict(inst))
        return out

    def get_instance(self, instance_id: str) -> dict[str, Any]:
        return dict(self.instances[instance_id])

    def get_instance_status(self, instance_id: str) -> dict[str, Any]:
        inst = self.instances[instance_id]
        seq = self.status_sequence.get(instance_id)
        if seq:
            inst["status"] = seq.pop(0)
        return {"id": instance_id, "status": inst["status"], "ip": inst.get("ip")}

    def select_instance_type(self, **kwargs: Any) -> dict[str, Any]:
        return dict(self.offers[0])

    def create_instance(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.created_payloads.append(payload)
        inst_id = f"inst-{self.next_seq:04d}"
        self.next_seq += 1
        inst = {
            "id": inst_id,
            "name": payload["name"],
            "status": "deploying",
            "gpu_type": payload.get("gpu_type") or "L40S",
            "gpu_count": payload.get("gpu_count", 1),
            # Mirror live Runcrate API returning display names like "Montreal, Canada".
            "region": payload.get("region") or "Montreal, Canada",
            "ip": "203.0.113.50",
            "cost_per_hour": 1.15,
            "created_at": f"2026-12-29T08:00:{self.next_seq:02d}Z",
        }
        self.instances[inst_id] = inst
        self.status_sequence[inst_id] = ["deploying", "running"]
        return dict(inst)

    def delete_instance(self, instance_id: str) -> DeleteResult:
        self.deleted_ids.append(instance_id)
        if instance_id not in self.instances:
            return DeleteResult(instance_id=instance_id, ended=True, status_code=404)
        if instance_id in self.paid_window_ids:
            return DeleteResult(
                instance_id=instance_id,
                ended=False,
                status_code=202,
                code="PAID_WINDOW",
                paid_until="2026-12-29T09:00:00Z",
            )
        self.instances[instance_id]["status"] = "terminated"
        return DeleteResult(instance_id=instance_id, ended=True, status_code=204)

    def list_instance_links(self, instance_id: str) -> list[dict[str, Any]]:
        return [dict(link) for link in self.links.get(instance_id, [])]

    def create_instance_link(
        self,
        instance_id: str,
        *,
        port: int,
        access: str = "public",
        sources: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        if self.fail_on_create_link:
            raise RuncrateAPIError("link quota reached", status_code=409)
        link = {
            "id": f"link-{instance_id}-{port}",
            "port": port,
            "access": access,
            "sources": list(sources or []),
            "url": f"https://{port}-{instance_id}.runcrate.app",
            "created_at": "2026-12-29T08:01:00Z",
        }
        self.links.setdefault(instance_id, []).append(link)
        return dict(link)

    def upload_file(self, instance_id: str, *, remote_path: str, content: str) -> dict[str, Any]:
        self.uploads.append((instance_id, remote_path, len(content)))
        return {"message": "ok", "path": remote_path}


def _http_response(
    status_code: int,
    payload: Any = None,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp.headers.update(headers or {})
    if payload is not None:
        resp._content = json.dumps(payload).encode("utf-8")
    else:
        resp._content = b""
    return resp


def test_target_uri_parsing() -> None:
    fake = FakeRuncrateClient()
    c1 = RuncrateDeploymentClient("runcrate", client=fake)  # type: ignore[arg-type]
    assert c1.default_region is None

    c2 = RuncrateDeploymentClient("runcrate:/eu-central", client=fake)  # type: ignore[arg-type]
    assert c2.default_region == "eu-central"

    c3 = RuncrateDeploymentClient("runcrate:/de/fra/2", client=fake)  # type: ignore[arg-type]
    assert c3.default_region == "de/fra/2"

    with pytest.raises(MlflowException):
        RuncrateDeploymentClient("runcrate://example.com/api", client=fake)  # type: ignore[arg-type]
    with pytest.raises(MlflowException):
        RuncrateDeploymentClient("runcrate:/us-east/", client=fake)  # type: ignore[arg-type]
    with pytest.raises(MlflowException):
        RuncrateDeploymentClient("sagemaker", client=fake)  # type: ignore[arg-type]


def test_full_lifecycle_create_list_get_predict_update_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mlflow_runcrate.deployment.time.sleep", lambda _: None)
    monkeypatch.setattr(
        "mlflow_runcrate.deployment.requests.get",
        lambda url, **kwargs: _http_response(200, {"status": "ok"}),
    )

    posted: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    def fake_post(
        url: str,
        *,
        data: bytes,
        headers: dict[str, str],
        **kwargs: Any,
    ) -> requests.Response:
        posted.append((url, json.loads(data.decode("utf-8")), headers))
        return _http_response(200, {"predictions": [0, 1]})

    monkeypatch.setattr("mlflow_runcrate.deployment.requests.post", fake_post)

    fake = FakeRuncrateClient()
    # Add an unrelated customer instance to verify list_deployments ignores it.
    fake.instances["other-99"] = {
        "id": "other-99",
        "name": "training-box-01",
        "status": "running",
        "gpu_type": "H100",
        "gpu_count": 1,
        "region": "us-east",
        "created_at": "2026-12-29T07:00:00Z",
    }

    client = RuncrateDeploymentClient("runcrate:/us-east", client=fake)  # type: ignore[arg-type]

    dep = client.create_deployment(
        name="fraud-detector",
        model_uri="s3://my-bucket/models/fraud-v1",
        config={
            "gpu_type": "L40S",
            "auth_token": "tok_secret_123",
            "poll_interval_seconds": 0.05,
        },
    )
    assert dep["name"] == "fraud-detector"
    assert dep["flavor"] == "python_function"
    assert dep["status"] == "running"
    assert dep["endpoint_url"] == "https://5000-inst-0001.runcrate.app"
    assert dep["region"] == "us-east"

    # Duplicate create must fail cleanly.
    with pytest.raises(MlflowException, match="already exists"):
        client.create_deployment("fraud-detector", "s3://my-bucket/models/fraud-v1")

    # List ignores non-mlflow instances.
    listed = client.list_deployments()
    assert [d["name"] for d in listed] == ["fraud-detector"]
    assert listed[0]["endpoint_url"] == "https://5000-inst-0001.runcrate.app"

    # Get returns full details.
    fetched = client.get_deployment("fraud-detector")
    assert fetched["instance_id"] == "inst-0001"
    assert fetched["endpoint_url"] == "https://5000-inst-0001.runcrate.app"

    # Predict with DataFrame containing Timestamp, NaT, and NaN serializes cleanly as strict JSON.
    df = pd.DataFrame(
        {
            "x": [1.0, float("nan")],
            "ts": [pd.Timestamp("2026-12-29T08:00:00Z"), pd.NaT],
        }
    )
    preds = client.predict("fraud-detector", df)
    assert isinstance(preds, PredictionsResponse)
    assert preds["predictions"] == [0, 1]
    assert list(preds.get_predictions(predictions_format="ndarray")) == [0, 1]  # type: ignore[no-untyped-call]
    assert posted[-1][0] == "https://5000-inst-0001.runcrate.app/invocations"
    assert posted[-1][1] == {
        "dataframe_split": {
            "columns": ["x", "ts"],
            "data": [
                [1.0, "2026-12-29T08:00:00+00:00"],
                [None, None],
            ],
        }
    }
    assert posted[-1][2]["Authorization"] == "Bearer tok_secret_123"

    # Blue/green update provisions inst-0002 before deleting inst-0001.
    updated = client.update_deployment(
        name="fraud-detector",
        model_uri="s3://my-bucket/models/fraud-v2",
        config={"poll_interval_seconds": 0.05},
    )
    assert updated["instance_id"] == "inst-0002"
    assert updated["flavor"] == "python_function"
    assert updated["replaced_instance_ids"] == ["inst-0001"]
    assert fake.instances["inst-0001"]["status"] == "terminated"
    assert fake.instances["inst-0002"]["status"] == "running"

    # Delete is idempotent.
    client.delete_deployment("fraud-detector")
    assert fake.instances["inst-0002"]["status"] == "terminated"
    client.delete_deployment("fraud-detector")  # No error on second delete!

    with pytest.raises(MlflowException, match="not found"):
        client.get_deployment("fraud-detector")


def test_local_model_upload_flow(
    sample_model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("mlflow_runcrate.deployment.time.sleep", lambda _: None)
    monkeypatch.setattr(
        "mlflow_runcrate.deployment.requests.get",
        lambda url, **kwargs: _http_response(200),
    )
    fake = FakeRuncrateClient()
    client = RuncrateDeploymentClient("runcrate", client=fake)  # type: ignore[arg-type]

    dep = client.create_deployment(
        name="local-iris",
        model_uri=str(sample_model_dir),
        config={"gpu_type": "L40S", "poll_interval_seconds": 0.05},
    )
    assert dep["endpoint_url"] == "https://5000-inst-0001.runcrate.app"
    # Selected direct VM from catalog (instance_type_id set).
    assert fake.created_payloads[0]["instance_type_id"] == "l40s-vm-1"
    # Uploaded tar.gz.b64 followed by model.ready sentinel.
    assert [u[1] for u in fake.uploads] == [
        "/opt/mlflow-runcrate/model.tar.gz.b64",
        "/opt/mlflow-runcrate/model.ready",
    ]


def test_cleanup_on_failure_deletes_orphaned_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mlflow_runcrate.deployment.time.sleep", lambda _: None)
    fake = FakeRuncrateClient()
    fake.fail_on_create_link = True
    client = RuncrateDeploymentClient("runcrate", client=fake)  # type: ignore[arg-type]

    with pytest.raises(MlflowException, match="link quota reached"):
        client.create_deployment(
            name="broken-deploy",
            model_uri="s3://my-bucket/model",
            config={"poll_interval_seconds": 0.05},
        )

    assert "inst-0001" in fake.deleted_ids
    assert fake.instances["inst-0001"]["status"] == "terminated"


def test_update_failure_preserves_existing_live_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mlflow_runcrate.deployment.time.sleep", lambda _: None)
    monkeypatch.setattr(
        "mlflow_runcrate.deployment.requests.get",
        lambda url, **kwargs: _http_response(200),
    )
    fake = FakeRuncrateClient()
    client = RuncrateDeploymentClient("runcrate", client=fake)  # type: ignore[arg-type]

    client.create_deployment(
        name="prod-model",
        model_uri="s3://my-bucket/v1",
        config={"poll_interval_seconds": 0.05},
    )
    # Fail link creation for the replacement generation.
    fake.fail_on_create_link = True
    with pytest.raises(MlflowException):
        client.update_deployment(
            name="prod-model",
            model_uri="s3://my-bucket/v2",
            config={"poll_interval_seconds": 0.05},
        )

    # Replacement cleaned up; original inst-0001 stays running!
    assert fake.instances["inst-0001"]["status"] == "running"
    assert fake.instances["inst-0002"]["status"] == "terminated"


def test_delete_handles_202_paid_window_without_raising(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("mlflow_runcrate.deployment.time.sleep", lambda _: None)
    monkeypatch.setattr(
        "mlflow_runcrate.deployment.requests.get",
        lambda url, **kwargs: _http_response(200),
    )
    fake = FakeRuncrateClient()
    fake.paid_window_ids.add("inst-0001")
    client = RuncrateDeploymentClient("runcrate", client=fake)  # type: ignore[arg-type]

    client.create_deployment(
        name="paid-win",
        model_uri="s3://my-bucket/v1",
        config={"poll_interval_seconds": 0.05},
    )
    with caplog.at_level("WARNING"):
        client.delete_deployment("paid-win")
    assert "PAID_WINDOW" in caplog.text


def test_update_selects_new_generation_even_when_old_in_paid_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mlflow_runcrate.deployment.time.sleep", lambda _: None)
    monkeypatch.setattr(
        "mlflow_runcrate.deployment.requests.get",
        lambda url, **kwargs: _http_response(200),
    )
    fake = FakeRuncrateClient()
    fake.paid_window_ids.add("inst-0001")
    client = RuncrateDeploymentClient("runcrate", client=fake)  # type: ignore[arg-type]

    # Inherited display-name region ("Montreal, Canada") must not fail update_deployment.
    d1 = client.create_deployment(
        name="rolling-app",
        model_uri="s3://my-bucket/v1",
        config={"poll_interval_seconds": 0.05},
    )
    assert d1["region"] == "Montreal, Canada"

    d2 = client.update_deployment(
        name="rolling-app",
        model_uri="s3://my-bucket/v2",
        config={"poll_interval_seconds": 0.05},
    )
    assert d2["instance_id"] == "inst-0002"
    # Even though inst-0001 stayed running due to 202 PAID_WINDOW, get/list select inst-0002.
    assert client.get_deployment("rolling-app")["instance_id"] == "inst-0002"
    assert [d["instance_id"] for d in client.list_deployments()] == ["inst-0002"]


def test_wait_ready_false_creates_link_without_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeRuncrateClient()
    client = RuncrateDeploymentClient("runcrate", client=fake)  # type: ignore[arg-type]
    dep = client.create_deployment(
        name="async-deploy",
        model_uri="s3://my-bucket/v1",
        config={"wait_ready": False},
    )
    assert dep["status"] == "deploying"
    assert dep["endpoint_url"] == "https://5000-inst-0001.runcrate.app"

    # Container/port-mapped offers return HTTP 422 before port_map is populated; must not tear down.
    def defer_422(instance_id: str, **kwargs: Any) -> dict[str, Any]:
        raise RuncrateAPIError(
            "This container instance publishes no ports for HTTPS links.", status_code=422
        )

    monkeypatch.setattr(fake, "create_instance_link", defer_422)
    dep2 = client.create_deployment(
        name="async-container",
        model_uri="s3://my-bucket/v1",
        config={"wait_ready": False},
    )
    assert dep2["status"] == "deploying"
    assert dep2["endpoint_url"] is None
    assert dep2["instance_id"] not in fake.deleted_ids
    assert fake.instances[dep2["instance_id"]]["status"] == "deploying"


def test_zero_hourly_rate_not_forwarded_as_expected_hourly_rate() -> None:
    fake = FakeRuncrateClient()
    fake.offers[0]["hourly_rate"] = 0.0
    client = RuncrateDeploymentClient("runcrate", client=fake)  # type: ignore[arg-type]
    client.create_deployment(
        name="zero-rate-offer",
        model_uri="s3://my-bucket/v1",
        config={"wait_ready": False, "allow_port_mapped": False},
    )
    assert "expected_hourly_rate" not in fake.created_payloads[0]


def test_update_preserves_ips_access_and_custom_port_and_omits_region_on_pinned_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mlflow_runcrate.deployment.time.sleep", lambda _: None)
    fake = FakeRuncrateClient()
    client = RuncrateDeploymentClient("runcrate:/us-east", client=fake)  # type: ignore[arg-type]

    d1 = client.create_deployment(
        name="private-model",
        model_uri="s3://my-bucket/v1",
        config={
            "port": 8080,
            "endpoint_access": "ips",
            "endpoint_sources": ["203.0.113.10/32"],
            "poll_interval_seconds": 0.05,
        },
    )
    assert d1["port"] == 8080
    assert d1["endpoint_access"] == "ips"
    # When catalog picks an instance_type_id, POST /instances must omit region.
    assert "instance_type_id" in fake.created_payloads[0]
    assert "region" not in fake.created_payloads[0]

    # Updating without repeating link options MUST preserve ips + sources + port 8080.
    d2 = client.update_deployment(
        name="private-model",
        model_uri="s3://my-bucket/v2",
        config={"poll_interval_seconds": 0.05},
    )
    assert d2["port"] == 8080
    assert d2["endpoint_access"] == "ips"
    new_links = fake.list_instance_links(d2["instance_id"])
    assert new_links[0]["access"] == "ips"
    assert new_links[0]["sources"] == ["203.0.113.10/32"]

    # Explicit override to public must clear inherited endpoint_sources cleanly.
    monkeypatch.setattr(
        "mlflow_runcrate.deployment.requests.get",
        lambda url, **kwargs: _http_response(200),
    )
    d3 = client.update_deployment(
        name="private-model",
        model_uri="s3://my-bucket/v3",
        config={"endpoint_access": "public", "poll_interval_seconds": 0.05},
    )
    assert d3["endpoint_access"] == "public"
    assert d3["port"] == 8080


def test_predict_handles_redirect_and_non_wrapped_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mlflow_runcrate.deployment.time.sleep", lambda _: None)
    monkeypatch.setattr(
        "mlflow_runcrate.deployment.requests.get",
        lambda url, **kwargs: _http_response(200),
    )
    fake = FakeRuncrateClient()
    client = RuncrateDeploymentClient("runcrate", client=fake)  # type: ignore[arg-type]
    client.create_deployment(
        name="bare-list",
        model_uri="s3://my-bucket/v1",
        config={"poll_interval_seconds": 0.05},
    )

    # Bare JSON list response is wrapped cleanly into PredictionsResponse.
    monkeypatch.setattr(
        "mlflow_runcrate.deployment.requests.post",
        lambda *args, **kwargs: _http_response(200, [0.1, 0.9]),
    )
    res = client.predict(endpoint="bare-list", inputs=[[1, 2], [3, 4]])
    assert res["predictions"] == [0.1, 0.9]
    assert list(res.get_predictions(predictions_format="ndarray")) == pytest.approx([0.1, 0.9])  # type: ignore[no-untyped-call]

    # Redirect (e.g. workspace link) produces clear actionable error.
    monkeypatch.setattr(
        "mlflow_runcrate.deployment.requests.post",
        lambda *args, **kwargs: _http_response(
            302, headers={"Location": "https://www.runcrate.ai/login"}
        ),
    )
    with pytest.raises(MlflowException, match="unexpected redirect"):
        client.predict("bare-list", {"instances": [[1, 2]]})


def test_run_local_invokes_mlflow_models_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> MagicMock:
        captured.append(cmd)
        res = MagicMock()
        res.returncode = 0
        return res

    monkeypatch.setattr("mlflow_runcrate.deployment.subprocess.run", fake_run)
    run_local("demo", "./my_model", config={"port": 8080, "workers": 2})
    assert captured
    cmd = captured[0]
    assert "models" in cmd and "serve" in cmd
    assert "--port" in cmd and "8080" in cmd
    assert "--workers" in cmd and "2" in cmd


def test_target_help_contains_key_docs() -> None:
    text = target_help()
    assert "runcrate" in text
    assert "an AI cloud" in text
    assert "RUNCRATE_API_KEY" in text
    assert "endpoint_access" in text
    assert "auth_token" in text
