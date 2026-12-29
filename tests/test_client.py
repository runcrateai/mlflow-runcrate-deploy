"""Tests for the hardened Runcrate /api/v1 HTTP client."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from mlflow_runcrate.client import (
    ExecResult,
    RuncrateAPIError,
    RuncrateAuthError,
    RuncrateClient,
    normalize_api_url,
    resolve_api_key,
)


def _mock_response(
    status_code: int,
    payload: Any = None,
    *,
    headers: dict[str, str] | None = None,
    text: str | None = None,
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status_code
    resp.headers.update(headers or {})
    if text is not None:
        resp._content = text.encode("utf-8")
    elif payload is not None:
        resp._content = json.dumps(payload).encode("utf-8")
    else:
        resp._content = b""
    return resp


def test_normalize_api_url_security_checks() -> None:
    assert normalize_api_url("https://www.runcrate.ai/api/v1/") == "https://www.runcrate.ai/api/v1"
    assert normalize_api_url("http://127.0.0.1:3100/api/v1") == "http://127.0.0.1:3100/api/v1"
    assert normalize_api_url("http://localhost:3100/api/v1") == "http://localhost:3100/api/v1"

    with pytest.raises(ValueError, match="insecure http"):
        normalize_api_url("http://api.runcrate.ai/api/v1")
    with pytest.raises(ValueError, match="credentials"):
        normalize_api_url("https://user:pass@www.runcrate.ai/api/v1")
    with pytest.raises(ValueError, match="query"):
        normalize_api_url("https://www.runcrate.ai/api/v1?foo=bar")


def test_resolve_api_key_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key_file = tmp_path / "api_key"
    key_file.write_text("rc_from_file\n", encoding="utf-8")

    monkeypatch.delenv("RUNCRATE_API_KEY", raising=False)
    assert resolve_api_key(api_key_file=str(key_file)) == "rc_from_file"

    monkeypatch.setenv("RUNCRATE_API_KEY", "rc_from_env")
    assert resolve_api_key(api_key_file=str(key_file)) == "rc_from_env"
    assert resolve_api_key(api_key="rc_explicit", api_key_file=str(key_file)) == "rc_explicit"

    monkeypatch.delenv("RUNCRATE_API_KEY", raising=False)
    with pytest.raises(RuncrateAuthError):
        resolve_api_key(api_key_file=str(tmp_path / "missing"))


def test_get_retries_5xx_and_429_but_post_never_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mlflow_runcrate.client.time.sleep", lambda _: None)
    client = RuncrateClient(api_key="rc_test", max_retries=2, retry_backoff=0.01)

    session = MagicMock()
    session.request.side_effect = [
        _mock_response(503, {"error": {"code": "unavailable", "message": "busy"}}),
        _mock_response(
            429,
            {"error": {"code": "rate_limited", "message": "slow"}},
            headers={"Retry-After": "1"},
        ),
        _mock_response(200, {"data": [{"id": "inst-1"}]}),
    ]
    monkeypatch.setattr(client, "_get_session", lambda: session)

    result = client.list_instances()
    assert result == [{"id": "inst-1"}]
    assert session.request.call_count == 3

    # POST /instances must NEVER retry on 5xx or 429 (avoid duplicate GPU launches).
    post_session = MagicMock()
    post_session.request.side_effect = [
        _mock_response(502, {"error": {"code": "bad_gateway", "message": "upstream"}}),
    ]
    monkeypatch.setattr(client, "_get_session", lambda: post_session)
    with pytest.raises(RuncrateAPIError) as exc_info:
        client.create_instance({"name": "mlflow-demo--12345678", "gpu_type": "H100"})
    assert exc_info.value.status_code == 502
    assert post_session.request.call_count == 1


def test_redirects_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    client = RuncrateClient(api_key="rc_test")
    session = MagicMock()
    session.request.return_value = _mock_response(
        302, headers={"Location": "https://evil.example/steal"}
    )
    monkeypatch.setattr(client, "_get_session", lambda: session)

    with pytest.raises(RuncrateAPIError) as exc_info:
        client.list_instances()
    assert exc_info.value.code == "unexpected_redirect"


def test_delete_instance_handles_204_404_and_202_paid_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = RuncrateClient(api_key="rc_test", max_retries=0)
    session = MagicMock()
    session.request.side_effect = [
        _mock_response(204),
        _mock_response(404, {"error": {"code": "not_found", "message": "missing"}}),
        _mock_response(
            202,
            {
                "data": {
                    "id": "inst-3",
                    "ended": False,
                    "code": "PAID_WINDOW",
                    "paid_until": "2026-12-29T12:00:00Z",
                    "message": "Scheduled stop at end of minimum billing window",
                }
            },
        ),
    ]
    monkeypatch.setattr(client, "_get_session", lambda: session)

    r1 = client.delete_instance("inst-1")
    assert r1.ended is True and r1.status_code == 204

    r2 = client.delete_instance("inst-2")
    assert r2.ended is True and r2.status_code == 404

    r3 = client.delete_instance("inst-3")
    assert r3.ended is False
    assert r3.status_code == 202
    assert r3.code == "PAID_WINDOW"
    assert r3.paid_until == "2026-12-29T12:00:00Z"


def test_select_instance_type_filters_price_and_port_mapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = RuncrateClient(api_key="rc_test")
    offers = [
        {
            "id": "l40s-container",
            "gpu_type": "L40S",
            "gpu_count": 1,
            "deployment_type": "container",
            "port_mapped": True,
            "hourly_rate": 0.90,
            "cpu_cores": 8,
            "memory_gb": 32,
            "storage_gb": 100,
        },
        {
            "id": "l40s-vm-expensive",
            "gpu_type": "L40S",
            "gpu_count": 1,
            "deployment_type": "vm",
            "port_mapped": False,
            "hourly_rate": 2.10,
            "cpu_cores": 16,
            "memory_gb": 64,
            "storage_gb": 200,
        },
        {
            "id": "l40s-vm-cheap",
            "gpu_type": "L40S",
            "gpu_count": 1,
            "deployment_type": "vm",
            "port_mapped": False,
            "hourly_rate": 1.25,
            "cpu_cores": 12,
            "memory_gb": 48,
            "storage_gb": 150,
        },
    ]
    monkeypatch.setattr(client, "list_instance_types", lambda **_: offers)

    # Port-mapped allowed -> picks cheapest overall.
    cheapest = client.select_instance_type(gpu_type="L40S", allow_port_mapped=True)
    assert cheapest["id"] == "l40s-container"

    # Direct VM required -> skips container, picks cheapest VM.
    vm = client.select_instance_type(gpu_type="L40S", allow_port_mapped=False)
    assert vm["id"] == "l40s-vm-cheap"

    # Price cap below cheapest VM -> raises clear error.
    with pytest.raises(RuncrateAPIError, match="No available Runcrate GPU offers"):
        client.select_instance_type(
            gpu_type="L40S", allow_port_mapped=False, max_hourly_rate=1.00
        )

    # Pinned container when direct VM required -> rejected before launch.
    with pytest.raises(RuncrateAPIError, match="container or port-mapped"):
        client.select_instance_type(instance_type_id="l40s-container", allow_port_mapped=False)


def test_select_instance_type_skips_term_only_and_enforces_eea(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = RuncrateClient(api_key="rc_test")
    offers = [
        {
            "id": "term-only-cheapest",
            "gpu_type": "H100",
            "gpu_count": 1,
            "deployment_type": "vm",
            "port_mapped": False,
            "term_only": True,
            "hourly_rate": 0.50,
            "region": "de/fra/2",
            "location": "Frankfurt, Germany",
        },
        {
            "id": "us-offer",
            "gpu_type": "H100",
            "gpu_count": 1,
            "deployment_type": "vm",
            "port_mapped": False,
            "term_only": False,
            "hourly_rate": 1.80,
            "region": "us-east-1",
            "location": "Newark, NJ, United States",
        },
        {
            "id": "eea-offer",
            "gpu_type": "H100",
            "gpu_count": 1,
            "deployment_type": "vm",
            "port_mapped": False,
            "term_only": False,
            "hourly_rate": 2.20,
            "region": "de/fra/2",
            "location": "Frankfurt, Germany",
        },
    ]
    monkeypatch.setattr(client, "list_instance_types", lambda **_: offers)

    # Skips term_only even though it is cheapest.
    picked = client.select_instance_type(gpu_type="H100")
    assert picked["id"] == "us-offer"

    # eea_only skips both term_only and US offer.
    eea = client.select_instance_type(gpu_type="H100", eea_only=True)
    assert eea["id"] == "eea-offer"

    # Pinned term_only rejected cleanly.
    with pytest.raises(RuncrateAPIError, match="term_only"):
        client.select_instance_type(instance_type_id="term-only-cheapest")

    # Pinned US offer with eea_only rejected cleanly.
    with pytest.raises(RuncrateAPIError, match="eea_only"):
        client.select_instance_type(instance_type_id="us-offer", eea_only=True)

    # Zoned ("Norway 3") and unlisted dash-style ("Germany (munich germany 1)") EEA offers pass.
    zoned_offers = [
        {
            "id": "norway-zoned",
            "gpu_type": "H100",
            "gpu_count": 1,
            "deployment_type": "vm",
            "port_mapped": False,
            "term_only": False,
            "hourly_rate": 2.00,
            "region": "oslo-norway-3",
            "location": "Norway 3",
        },
        {
            "id": "germany-unlisted",
            "gpu_type": "H100",
            "gpu_count": 1,
            "deployment_type": "vm",
            "port_mapped": False,
            "term_only": False,
            "hourly_rate": 1.90,
            "region": "munich-germany-1",
            "location": "Germany (munich germany 1)",
        },
    ]
    monkeypatch.setattr(client, "list_instance_types", lambda **_: zoned_offers)
    assert client.select_instance_type(gpu_type="H100", eea_only=True)["id"] == "germany-unlisted"
    assert (
        client.select_instance_type(instance_type_id="norway-zoned", eea_only=True)["id"]
        == "norway-zoned"
    )


def test_path_segment_rejects_traversal() -> None:
    client = RuncrateClient(api_key="rc_test")
    with pytest.raises(ValueError, match="disallowed path characters"):
        client.get_instance("../secrets")


def test_exec_command_contract_validation_and_no_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    client = RuncrateClient(api_key="rc_test", max_retries=2, retry_backoff=0.01)
    session = MagicMock()
    session.request.return_value = _mock_response(200, {"data": {"exitCode": 0, "output": "ok\n"}})
    monkeypatch.setattr(client, "_get_session", lambda: session)

    res = client.exec_command("inst-1", "echo ok", timeout_ms=120_000)
    assert res == ExecResult(exit_code=0, output="ok\n")
    call_kwargs = session.request.call_args.kwargs
    assert call_kwargs["json"] == {"command": "echo ok", "timeout": 60_000}

    # POST /exec must never retry on 5xx.
    session_5xx = MagicMock()
    session_5xx.request.return_value = _mock_response(
        502, {"error": {"code": "ssh_failed", "message": "booting"}}
    )
    monkeypatch.setattr(client, "_get_session", lambda: session_5xx)
    with pytest.raises(RuncrateAPIError) as exc_info:
        client.exec_command("inst-1", "echo ok")
    assert exc_info.value.status_code == 502
    assert session_5xx.request.call_count == 1

    # Invalid exitCode type raises API error.
    session_bad = MagicMock()
    session_bad.request.return_value = _mock_response(
        200, {"data": {"exitCode": True, "output": ""}}
    )
    monkeypatch.setattr(client, "_get_session", lambda: session_bad)
    with pytest.raises(RuncrateAPIError, match="exitCode"):
        client.exec_command("inst-1", "echo ok")

    with pytest.raises(ValueError, match="non-empty"):
        client.exec_command("inst-1", "   ")
    with pytest.raises(ValueError, match="10,000"):
        client.exec_command("inst-1", "x" * 10_001)
