"""MLflow deployment plugin entrypoint for Runcrate GPU instances.

Note: MLflow's ``DeploymentPlugins`` loader inspects this module and requires:
1. Exactly one subclass of ``mlflow.deployments.BaseDeploymentClient`` in the module namespace.
2. Module-level ``target_help()`` and ``run_local(name, model_uri, flavor=None, config=None)``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any, cast
from urllib.parse import urlparse

import mlflow
import requests
from mlflow.deployments import BaseDeploymentClient, PredictionsResponse
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INTERNAL_ERROR,
    INVALID_PARAMETER_VALUE,
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_DOES_NOT_EXIST,
)

from mlflow_runcrate.bootstrap import (
    REMOTE_AUTH_PROXY_PATH,
    REMOTE_BUNDLE_B64_PATH,
    REMOTE_BUNDLE_READY_PATH,
    REMOTE_WORK_DIR,
    build_launch_env,
    encode_launch_script,
    prepare_model_source,
    render_launch_script,
)
from mlflow_runcrate.client import (
    RuncrateAPIError,
    RuncrateAuthError,
    RuncrateClient,
)
from mlflow_runcrate.config import (
    ALLOWED_GPU_COUNTS,
    DEFAULT_GPU_TYPE,
    DEFAULT_PREDICT_TIMEOUT_SECONDS,
    DEFAULT_SERVING_PORT,
    DeploymentConfig,
    EndpointAccess,
    parse_deployment_config,
    validate_region,
)
from mlflow_runcrate.naming import (
    DEPLOYMENT_PREFIX,
    build_instance_name,
    parse_instance_name,
    validate_deployment_name,
)

logger = logging.getLogger(__name__)

DEFAULT_FLAVOR = "python_function"
_ACTIVE_IGNORE_STATUSES = frozenset({"terminated"})
_FAILED_BOOT_STATUSES = frozenset({"error", "terminated"})
_PROBEABLE_STATUSES = frozenset({"running", "deployed"})
_MLFLOW_SCORING_KEYS = frozenset(
    {"dataframe_split", "dataframe_records", "instances", "inputs", "messages"}
)
_AUTH_TOKEN_ENV = "MLFLOW_RUNCRATE_AUTH_TOKEN"


def _build_local_ping_command(port: int) -> str:
    """Build a loopback HTTP readiness check command for non-public (ips/workspace) VMs."""
    py_code = (
        "import http.client, sys\n"
        "for path in ('/ping', '/health'):\n"
        "    conn = None\n"
        "    try:\n"
        f"        conn = http.client.HTTPConnection('127.0.0.1', {int(port)}, timeout=5)\n"
        "        conn.request('GET', path)\n"
        "        code = conn.getresponse().status\n"
        "    except Exception as exc:\n"
        "        print(f'ERR:{exc}')\n"
        "        sys.exit(1)\n"
        "    finally:\n"
        "        if conn is not None:\n"
        "            conn.close()\n"
        "    if code == 200:\n"
        "        sys.exit(0)\n"
        "    if code not in (404, 405):\n"
        "        print(f'HTTP {code} from {path}')\n"
        "        sys.exit(1)\n"
        "print('HTTP 404/405 from /ping and /health')\n"
        "sys.exit(1)\n"
    )
    return f"python3 -c {shlex.quote(py_code)}"


def _parse_target_uri(target_uri: str) -> str | None:
    """Parse ``runcrate`` or ``runcrate:/<region>`` into an optional default region."""
    if not isinstance(target_uri, str) or not target_uri.strip():
        raise MlflowException(
            "target_uri must be 'runcrate' or 'runcrate:/<region>'.",
            error_code=INVALID_PARAMETER_VALUE,
        )
    cleaned = target_uri.strip()
    if cleaned == "runcrate":
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme != "runcrate":
        raise MlflowException(
            f"Unsupported target URI {target_uri!r}: expected 'runcrate' or 'runcrate:/<region>'.",
            error_code=INVALID_PARAMETER_VALUE,
        )
    if parsed.netloc or parsed.query or parsed.fragment:
        raise MlflowException(
            f"Invalid Runcrate target URI {target_uri!r}: use 'runcrate' or 'runcrate:/<region>' "
            "(set RUNCRATE_API_URL to override the Runcrate API endpoint).",
            error_code=INVALID_PARAMETER_VALUE,
        )
    suffix = parsed.path.lstrip("/")
    if not suffix:
        return None
    if suffix.endswith("/") or "//" in suffix:
        raise MlflowException(
            f"Invalid Runcrate target URI {target_uri!r}: region suffix must not have empty "
            "path segments (use e.g. 'runcrate:/us-east' or 'runcrate:/de/fra/2').",
            error_code=INVALID_PARAMETER_VALUE,
        )
    try:
        return validate_region(suffix)
    except ValueError as exc:
        raise MlflowException(str(exc), error_code=INVALID_PARAMETER_VALUE) from exc


def _sanitize_json_value(value: Any) -> Any:
    """Recursively normalize numpy/pandas/datetime/NaN values into strict RFC 8259 JSON types."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    # Check pandas NA/NaT sentinels BEFORE datetime/isoformat (NaT defines .isoformat()).
    cls = type(value)
    if cls.__module__.startswith("pandas") and cls.__name__ in {"NAType", "NaTType"}:
        return None
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "isoformat") and callable(value.isoformat):
        return value.isoformat()
    if hasattr(value, "item") and callable(value.item):
        return _sanitize_json_value(value.item())
    if hasattr(value, "tolist") and callable(value.tolist):
        return _sanitize_json_value(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


def _serialize_inputs(inputs: Any) -> dict[str, Any]:
    """Convert supported Python/pandas/numpy inputs into an MLflow ``/invocations`` JSON body."""
    if inputs is None:
        raise MlflowException(
            "Prediction inputs must not be None.",
            error_code=INVALID_PARAMETER_VALUE,
        )

    # Duck-type pandas.DataFrame without requiring pandas at runtime.
    cls = type(inputs)
    if cls.__name__ == "DataFrame" and cls.__module__.startswith("pandas"):
        split = inputs.to_dict(orient="split")
        return {
            "dataframe_split": {
                "columns": _sanitize_json_value(split["columns"]),
                "data": _sanitize_json_value(split["data"]),
            }
        }

    if isinstance(inputs, Mapping):
        plain = {str(k): _sanitize_json_value(v) for k, v in inputs.items()}
        if any(key in plain for key in _MLFLOW_SCORING_KEYS):
            return plain
        return {"inputs": plain}

    # Duck-type numpy.ndarray without requiring numpy at runtime.
    if hasattr(inputs, "tolist") and callable(inputs.tolist):
        return {"instances": _sanitize_json_value(inputs.tolist())}

    if isinstance(inputs, list):
        return {"instances": _sanitize_json_value(inputs)}

    raise MlflowException(
        f"Unsupported prediction input type {cls.__name__!r}. "
        "Pass a pandas.DataFrame, dict, list, or numpy.ndarray.",
        error_code=INVALID_PARAMETER_VALUE,
    )


def _clean_auth_token(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise MlflowException(
            "Auth token must not contain newline or NUL characters.",
            error_code=INVALID_PARAMETER_VALUE,
        )
    return cleaned


def _select_endpoint_link(
    links: list[dict[str, Any]],
    *,
    preferred_port: int | None = None,
) -> dict[str, Any] | None:
    """Pick the best HTTPS link from an instance's link list."""
    valid = [link for link in links if isinstance(link.get("url"), str) and link["url"]]
    if not valid:
        return None
    if preferred_port is not None:
        for link in valid:
            if link.get("port") == preferred_port:
                return link
    for link in valid:
        if link.get("port") == DEFAULT_SERVING_PORT:
            return link
    return valid[0]


def _instance_sort_key(instance: dict[str, Any]) -> tuple[int, str, str]:
    """Order instances so running/deploying generations beat paused/error, then newest first."""
    status = str(instance.get("status") or "").lower()
    priority = 2 if status == "running" else (1 if status in {"starting", "deploying"} else 0)
    created = str(instance.get("created_at") or "")
    inst_id = str(instance.get("id") or "")
    return (priority, created, inst_id)


def _format_deployment(
    deployment_name: str,
    instance: dict[str, Any],
    *,
    flavor: str = DEFAULT_FLAVOR,
    model_uri: str | None = None,
    link: dict[str, Any] | None = None,
    replaced_instance_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Format a Runcrate instance record as an MLflow deployment metadata dictionary."""
    result: dict[str, Any] = {
        "name": deployment_name,
        "flavor": flavor,
        "instance_id": instance.get("id"),
        "instance_name": instance.get("name"),
        "status": instance.get("status"),
        "endpoint_url": link.get("url") if link else None,
        "endpoint_access": link.get("access") if link else None,
        "port": link.get("port") if link else None,
        "gpu_type": instance.get("gpu_type"),
        "gpu_count": instance.get("gpu_count"),
        "region": instance.get("region"),
        "cost_per_hour": instance.get("cost_per_hour"),
        "created_at": instance.get("created_at"),
    }
    if model_uri is not None:
        result["model_uri"] = model_uri
    if replaced_instance_ids:
        result["replaced_instance_ids"] = replaced_instance_ids
    return result


class RuncrateDeploymentClient(BaseDeploymentClient):
    """MLflow ``BaseDeploymentClient`` targeting Runcrate GPU instances."""

    def __init__(
        self,
        target_uri: str,
        *,
        api_key: str | None = None,
        api_key_file: str | None = None,
        api_url: str | None = None,
        client: RuncrateClient | None = None,
    ) -> None:
        super().__init__(target_uri)  # type: ignore[no-untyped-call]
        self._default_region = _parse_target_uri(target_uri)
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else RuncrateClient(api_key=api_key, api_key_file=api_key_file, api_url=api_url)
        )
        # In-memory per-deployment auth tokens and predict timeouts for this client instance.
        self._auth_tokens: dict[str, str] = {}
        self._predict_timeouts: dict[str, float] = {}
        self._preferred_ports: dict[str, int] = {}

    @property
    def default_region(self) -> str | None:
        """Default Runcrate region parsed from ``target_uri``, if any."""
        return self._default_region

    def close(self) -> None:
        """Close owned HTTP sessions."""
        if self._owns_client:
            self._client.close()

    def _active_instances_by_deployment(self) -> dict[str, list[dict[str, Any]]]:
        try:
            instances = self._client.list_instances(search=DEPLOYMENT_PREFIX)
        except (RuncrateAPIError, RuncrateAuthError) as exc:
            raise MlflowException(str(exc), error_code=INTERNAL_ERROR) from exc

        grouped: dict[str, list[dict[str, Any]]] = {}
        for inst in instances:
            status = str(inst.get("status") or "").lower()
            if status in _ACTIVE_IGNORE_STATUSES:
                continue
            raw_name = inst.get("name")
            if not isinstance(raw_name, str):
                continue
            parsed = parse_instance_name(raw_name)
            if parsed is None:
                continue
            grouped.setdefault(parsed.deployment_name, []).append(inst)

        for dep_list in grouped.values():
            dep_list.sort(key=_instance_sort_key, reverse=True)
        return grouped

    def _wait_for_instance_running(
        self,
        instance_id: str,
        *,
        deadline: float,
        poll_interval: float,
    ) -> dict[str, Any]:
        last_status = "starting"
        while True:
            try:
                status_info = self._client.get_instance_status(instance_id)
            except RuncrateAPIError as exc:
                raise MlflowException(
                    f"Failed polling Runcrate instance {instance_id}: {exc}",
                    error_code=INTERNAL_ERROR,
                ) from exc

            last_status = str(status_info.get("status") or "").lower()
            if last_status == "running":
                return status_info
            if last_status in _FAILED_BOOT_STATUSES:
                raise MlflowException(
                    f"Runcrate instance {instance_id} entered status {last_status!r} during boot.",
                    error_code=INTERNAL_ERROR,
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MlflowException(
                    f"Timed out waiting for Runcrate instance {instance_id} to reach 'running' "
                    f"(last status: {last_status!r}).",
                    error_code=INTERNAL_ERROR,
                )
            time.sleep(min(poll_interval, remaining))

    def _wait_for_endpoint_ready(
        self,
        endpoint_url: str,
        *,
        instance_id: str,
        deadline: float,
        poll_interval: float,
    ) -> None:
        base = endpoint_url.rstrip("/")
        last_error: str = "no response"
        while True:
            # Verify the underlying instance did not fail while the model server boots.
            try:
                status_info = self._client.get_instance_status(instance_id)
                inst_status = str(status_info.get("status") or "").lower()
                if inst_status in _FAILED_BOOT_STATUSES:
                    raise MlflowException(
                        f"Runcrate instance {instance_id} entered status {inst_status!r} "
                        "while waiting for the model server to become ready.",
                        error_code=INTERNAL_ERROR,
                    )
            except RuncrateAPIError as exc:
                last_error = str(exc)

            try:
                resp = requests.get(
                    f"{base}/ping",
                    timeout=min(10.0, max(1.0, deadline - time.monotonic())),
                    allow_redirects=False,
                )
                if resp.status_code == 200:
                    return
                if resp.status_code in {404, 405}:
                    health_resp = requests.get(
                        f"{base}/health",
                        timeout=min(10.0, max(1.0, deadline - time.monotonic())),
                        allow_redirects=False,
                    )
                    if health_resp.status_code == 200:
                        return
                    last_error = f"HTTP {health_resp.status_code} from /health"
                else:
                    last_error = f"HTTP {resp.status_code} from /ping"
            except requests.RequestException as exc:
                last_error = str(exc)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MlflowException(
                    f"Timed out waiting for MLflow server at {base} to respond on /ping or "
                    f"/health (last error: {last_error}). Inspect /var/log/mlflow-runcrate.log "
                    f"on instance {instance_id} for details.",
                    error_code=INTERNAL_ERROR,
                )
            time.sleep(min(poll_interval, remaining))

    def _wait_for_local_endpoint_ready(
        self,
        *,
        instance_id: str,
        port: int,
        deadline: float,
        poll_interval: float,
    ) -> None:
        """Verify /ping (or /health) over loopback via /exec for ips/workspace links."""
        probe_cmd = _build_local_ping_command(port)
        last_error = "no response"
        while True:
            try:
                status_info = self._client.get_instance_status(instance_id)
                inst_status = str(status_info.get("status") or "").lower()
                if inst_status in _FAILED_BOOT_STATUSES:
                    raise MlflowException(
                        f"Runcrate instance {instance_id} entered status {inst_status!r} "
                        "while waiting for the model server to become ready.",
                        error_code=INTERNAL_ERROR,
                    )
            except RuncrateAPIError as exc:
                last_error = str(exc)

            remaining = deadline - time.monotonic()
            timeout_ms = min(15_000, max(3_000, int(max(1.0, remaining) * 1000)))
            try:
                result = self._client.exec_command(
                    instance_id,
                    probe_cmd,
                    timeout_ms=timeout_ms,
                )
                if result.exit_code == 0:
                    return
                detail = result.output.strip()[:200]
                last_error = detail or f"probe exited with code {result.exit_code}"
            except RuncrateAuthError as exc:
                raise MlflowException(str(exc), error_code=INTERNAL_ERROR) from exc
            except RuncrateAPIError as exc:
                if exc.status_code in {401, 403, 404, 409}:
                    raise MlflowException(
                        f"Cannot verify readiness on Runcrate instance {instance_id} via /exec: "
                        f"{exc}",
                        error_code=INTERNAL_ERROR,
                    ) from exc
                last_error = str(exc)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MlflowException(
                    f"Timed out waiting for MLflow server on instance {instance_id} "
                    f"(127.0.0.1:{port}) to respond on /ping or /health "
                    f"(last error: {last_error}). Inspect /var/log/mlflow-runcrate.log "
                    f"on instance {instance_id} for details.",
                    error_code=INTERNAL_ERROR,
                )
            time.sleep(min(poll_interval, remaining))

    def _detect_existing_auth_protection(
        self,
        *,
        instance_id: str,
        instance_status: str,
        existing_link: dict[str, Any] | None,
    ) -> bool | None:
        """Detect whether an existing live deployment enforces Bearer auth.

        Returns ``True`` if Bearer auth is confirmed active, ``False`` if confirmed inactive,
        or ``None`` if the instance could not be probed (e.g., still booting, stopped, or
        unreachable).
        """
        if instance_status not in _PROBEABLE_STATUSES:
            return None

        if (
            existing_link is not None
            and existing_link.get("access") == "public"
            and isinstance(existing_link.get("url"), str)
            and existing_link["url"]
        ):
            probe_url = f"{existing_link['url'].rstrip('/')}/invocations"
            try:
                resp = requests.get(probe_url, timeout=10.0, allow_redirects=False)
                if resp.status_code == 401:
                    return True
                # MLflow's /invocations only accepts POST (405 on GET). Do not treat 200/404 as
                # confirmed unauthenticated because an unsynced HTTPS proxy route can return them.
                if resp.status_code in {400, 405, 415, 422}:
                    return False
            except requests.RequestException:
                pass

        if instance_id:
            # Check both auth_proxy.py and /etc/runcrate/secrets.env (silently, never printing
            # secrets). Exit 0 = auth confirmed; 1 = bootstrap dir exists with no auth; 2 = not
            # initialized yet (indeterminate).
            proxy_q = shlex.quote(REMOTE_AUTH_PROXY_PATH)
            work_q = shlex.quote(REMOTE_WORK_DIR)
            check_cmd = (
                f"if [ -f {proxy_q} ] || "
                "grep -qE '^(export[[:space:]]+)?MLFLOW_RUNCRATE_AUTH_TOKEN=.+' "
                "/etc/runcrate/secrets.env 2>/dev/null; then exit 0; "
                f"elif [ -d {work_q} ]; then exit 1; else exit 2; fi"
            )
            try:
                res = self._client.exec_command(instance_id, check_cmd, timeout_ms=10_000)
                if res.exit_code == 0:
                    return True
                if res.exit_code == 1:
                    return False
            except (RuncrateAPIError, RuncrateAuthError):
                return None

        return None

    def _upload_with_boot_retry(
        self,
        instance_id: str,
        *,
        remote_path: str,
        content: str,
        deadline: float,
        poll_interval: float,
    ) -> None:
        """Upload a fixed path to a newly running VM, retrying transient early-boot SSH lags."""
        while True:
            try:
                self._client.upload_file(
                    instance_id,
                    remote_path=remote_path,
                    content=content,
                )
                return
            except RuncrateAPIError as exc:
                non_retryable = exc.status_code in {401, 403, 404, 409, 413, 422}
                remaining = deadline - time.monotonic()
                if non_retryable or remaining <= 0:
                    raise
                logger.debug(
                    "Early-boot upload to %s (%s) got %s; retrying",
                    instance_id,
                    remote_path,
                    exc,
                )
                time.sleep(min(poll_interval, remaining))

    def _provision_instance(
        self,
        *,
        deployment_name: str,
        model_uri: str,
        flavor: str,
        cfg: DeploymentConfig,
    ) -> dict[str, Any]:
        try:
            active_tracking_uri = mlflow.get_tracking_uri()
        except Exception:
            active_tracking_uri = None

        try:
            model_source = prepare_model_source(
                model_uri,
                config=cfg,
                tracking_uri=active_tracking_uri,
            )
        except ValueError as exc:
            raise MlflowException(str(exc), error_code=INVALID_PARAMETER_VALUE) from exc

        uploading_local = model_source.kind == "local_upload"
        require_direct_vm = cfg.requires_direct_vm(uploading_local_model=uploading_local)
        allow_port_mapped = cfg.allow_port_mapped and not require_direct_vm

        needs_catalog_lookup = (
            cfg.max_hourly_rate is not None
            or not allow_port_mapped
            or (cfg.instance_type_id is not None and cfg.eea_only)
        )

        selected_type_id = cfg.instance_type_id
        expected_hourly_rate = cfg.expected_hourly_rate
        if needs_catalog_lookup:
            try:
                offer = self._client.select_instance_type(
                    gpu_type=cfg.gpu_type,
                    gpu_count=cfg.gpu_count,
                    region=cfg.region,
                    cpu_cores=cfg.cpu_cores,
                    memory=cfg.memory,
                    storage=cfg.storage,
                    include_community=cfg.include_community,
                    include_spot=cfg.include_spot,
                    eea_only=cfg.eea_only,
                    max_hourly_rate=cfg.max_hourly_rate,
                    allow_port_mapped=allow_port_mapped,
                    instance_type_id=cfg.instance_type_id,
                )
            except (RuncrateAPIError, RuncrateAuthError) as exc:
                raise MlflowException(str(exc), error_code=INTERNAL_ERROR) from exc
            selected_type_id = str(offer["id"])
            if expected_hourly_rate is None and offer.get("hourly_rate") is not None:
                try:
                    rate_val = float(offer["hourly_rate"])
                    if math.isfinite(rate_val) and rate_val > 0:
                        expected_hourly_rate = rate_val
                except (TypeError, ValueError):
                    expected_hourly_rate = None

        try:
            launch_script = render_launch_script(cfg, model_source=model_source)
        except ValueError as exc:
            raise MlflowException(str(exc), error_code=INVALID_PARAMETER_VALUE) from exc

        env_vars = build_launch_env(
            cfg,
            model_source=model_source,
            effective_tracking_uri=active_tracking_uri,
        )

        instance_name = build_instance_name(deployment_name)
        payload: dict[str, Any] = {
            "name": instance_name,
            "launch_script_base64": encode_launch_script(launch_script),
        }
        if selected_type_id is not None:
            payload["instance_type_id"] = selected_type_id
        elif cfg.gpu_type is not None:
            payload["gpu_type"] = cfg.gpu_type
            payload["gpu_count"] = cfg.gpu_count
            if cfg.region is not None:
                payload["region"] = cfg.region
        if cfg.cpu_cores is not None:
            payload["cpu_cores"] = cfg.cpu_cores
        if cfg.memory is not None:
            payload["memory"] = cfg.memory
        if cfg.storage is not None:
            payload["storage"] = cfg.storage
        if cfg.template is not None:
            payload["template"] = cfg.template
        if cfg.storage_id is not None:
            payload["storage_id"] = cfg.storage_id
        if cfg.ssh_key_id is not None:
            payload["ssh_key_id"] = cfg.ssh_key_id
        if cfg.include_community:
            payload["include_community"] = True
        if cfg.include_spot:
            payload["include_spot"] = True
        if cfg.eea_only:
            payload["eea_only"] = True
        if expected_hourly_rate is not None:
            payload["expected_hourly_rate"] = expected_hourly_rate
        if cfg.max_runtime_minutes is not None:
            payload["max_runtime_minutes"] = cfg.max_runtime_minutes
        if cfg.idle_shutdown_minutes is not None:
            payload["idle_shutdown_minutes"] = cfg.idle_shutdown_minutes
        if cfg.auto_stop_action == "pause":
            payload["auto_stop_action"] = "pause"
        if env_vars:
            payload["env_vars"] = env_vars

        try:
            created = self._client.create_instance(payload)
        except (RuncrateAPIError, RuncrateAuthError) as exc:
            raise MlflowException(str(exc), error_code=INTERNAL_ERROR) from exc

        instance_id = str(created.get("id") or "")
        if not instance_id:
            raise MlflowException(
                "Runcrate POST /instances response did not include an instance ID.",
                error_code=INTERNAL_ERROR,
            )

        deadline = time.monotonic() + cfg.ready_timeout_seconds
        link: dict[str, Any] | None = None
        instance_view = created

        try:
            if cfg.wait_ready or uploading_local:
                self._wait_for_instance_running(
                    instance_id,
                    deadline=deadline,
                    poll_interval=cfg.poll_interval_seconds,
                )
                instance_view = self._client.get_instance(instance_id)

                if uploading_local:
                    assert model_source.bundle_b64 is not None
                    self._upload_with_boot_retry(
                        instance_id,
                        remote_path=REMOTE_BUNDLE_B64_PATH,
                        content=model_source.bundle_b64,
                        deadline=deadline,
                        poll_interval=cfg.poll_interval_seconds,
                    )
                    self._upload_with_boot_retry(
                        instance_id,
                        remote_path=REMOTE_BUNDLE_READY_PATH,
                        content="ready\n",
                        deadline=deadline,
                        poll_interval=cfg.poll_interval_seconds,
                    )

                link = self._client.create_instance_link(
                    instance_id,
                    port=cfg.port,
                    access=cfg.endpoint_access,
                    sources=cfg.endpoint_sources if cfg.endpoint_access == "ips" else None,
                )
                endpoint_url = str(link.get("url") or "")
                if cfg.wait_ready:
                    if endpoint_url and cfg.endpoint_access == "public":
                        self._wait_for_endpoint_ready(
                            endpoint_url,
                            instance_id=instance_id,
                            deadline=deadline,
                            poll_interval=cfg.poll_interval_seconds,
                        )
                    else:
                        self._wait_for_local_endpoint_ready(
                            instance_id=instance_id,
                            port=cfg.port,
                            deadline=deadline,
                            poll_interval=cfg.poll_interval_seconds,
                        )
            else:
                try:
                    link = self._client.create_instance_link(
                        instance_id,
                        port=cfg.port,
                        access=cfg.endpoint_access,
                        sources=cfg.endpoint_sources if cfg.endpoint_access == "ips" else None,
                    )
                except RuncrateAPIError as exc:
                    if exc.status_code not in {400, 409, 422}:
                        raise
                    logger.debug(
                        "Deferring HTTPS link creation for %s while instance initializes: %s",
                        instance_id,
                        exc,
                    )
        except Exception as exc:
            if cfg.cleanup_on_failure:
                try:
                    self._client.delete_instance(instance_id)
                except Exception as cleanup_exc:
                    logger.warning(
                        "Failed to clean up Runcrate instance %s after error: %s",
                        instance_id,
                        cleanup_exc,
                    )
            if isinstance(exc, MlflowException):
                raise
            raise MlflowException(str(exc), error_code=INTERNAL_ERROR) from exc

        if cfg.auth_token is not None:
            self._auth_tokens[deployment_name] = cfg.auth_token
        else:
            self._auth_tokens.pop(deployment_name, None)
        self._predict_timeouts[deployment_name] = cfg.predict_timeout_seconds
        self._preferred_ports[deployment_name] = cfg.port

        return _format_deployment(
            deployment_name,
            instance_view,
            flavor=flavor,
            model_uri=model_uri,
            link=link,
        )

    # ------------------------------------------------------------------ BaseDeploymentClient

    def create_deployment(
        self,
        name: str,
        model_uri: str,
        flavor: str | None = None,
        config: dict[str, Any] | None = None,
        endpoint: str | None = None,
    ) -> dict[str, Any]:
        """Deploy an MLflow model to a new Runcrate GPU instance."""
        del endpoint  # Single-deployment-per-endpoint target.
        try:
            clean_name = validate_deployment_name(name)
        except ValueError as exc:
            raise MlflowException(str(exc), error_code=INVALID_PARAMETER_VALUE) from exc

        try:
            cfg = parse_deployment_config(
                config,
                default_region=self._default_region,
                default_auth_token=os.environ.get(_AUTH_TOKEN_ENV),
            )
        except ValueError as exc:
            raise MlflowException(str(exc), error_code=INVALID_PARAMETER_VALUE) from exc

        existing = self._active_instances_by_deployment().get(clean_name)
        if existing:
            raise MlflowException(
                f"Deployment {clean_name!r} already exists on Runcrate "
                f"(instance {existing[0].get('id')}). Use update_deployment or delete_deployment.",
                error_code=RESOURCE_ALREADY_EXISTS,
            )

        return self._provision_instance(
            deployment_name=clean_name,
            model_uri=model_uri,
            flavor=flavor or DEFAULT_FLAVOR,
            cfg=cfg,
        )

    def update_deployment(
        self,
        name: str,
        model_uri: str | None = None,
        flavor: str | None = None,
        config: dict[str, Any] | None = None,
        endpoint: str | None = None,
    ) -> dict[str, Any]:
        """Replace an existing Runcrate deployment via blue/green rollout.

        Provisions and health-checks the replacement instance before terminating the previous
        generation. Each update allocates a new instance HTTPS URL; ``client.predict()`` resolves
        the active generation automatically, while direct HTTP callers holding a saved
        ``endpoint_url`` should refresh it from the returned dict or ``get_deployment()``.
        """
        del endpoint
        try:
            clean_name = validate_deployment_name(name)
        except ValueError as exc:
            raise MlflowException(str(exc), error_code=INVALID_PARAMETER_VALUE) from exc

        if not model_uri:
            raise MlflowException(
                "update_deployment requires 'model_uri' because Runcrate instances do not store "
                "the previous MLflow model URI in instance metadata.",
                error_code=INVALID_PARAMETER_VALUE,
            )

        existing = self._active_instances_by_deployment().get(clean_name)
        if not existing:
            raise MlflowException(
                f"Deployment {clean_name!r} was not found on Runcrate.",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )

        current = existing[0]
        raw_gpu_type = current.get("gpu_type")
        inherited_gpu = (
            str(raw_gpu_type)
            if isinstance(raw_gpu_type, str) and raw_gpu_type.strip()
            else DEFAULT_GPU_TYPE
        )
        raw_gpu_count = current.get("gpu_count")
        inherited_gpu_count = (
            int(raw_gpu_count)
            if isinstance(raw_gpu_count, int) and raw_gpu_count in ALLOWED_GPU_COUNTS
            else 1
        )
        raw_region = current.get("region")
        inherited_region = (
            str(raw_region)
            if isinstance(raw_region, str) and raw_region.strip()
            else self._default_region
        )
        explicit_auth_provided = config is not None and "auth_token" in config
        inherited_auth = self._auth_tokens.get(clean_name) or _clean_auth_token(
            os.environ.get(_AUTH_TOKEN_ENV)
        )

        # Preserve existing HTTPS link security (access, CIDRs, port) fail-closed across updates.
        inherited_port = self._preferred_ports.get(clean_name, DEFAULT_SERVING_PORT)
        inherited_access: EndpointAccess = "public"
        inherited_sources: tuple[str, ...] = ()
        existing_link: dict[str, Any] | None = None
        current_id = str(current.get("id") or "")
        current_status = str(current.get("status") or "").lower()
        if current_id:
            try:
                current_links = self._client.list_instance_links(current_id)
            except (RuncrateAPIError, RuncrateAuthError) as exc:
                raise MlflowException(
                    f"Failed to read existing HTTPS link settings for {clean_name!r} "
                    f"(instance {current_id}); refusing to update without preserving link "
                    f"access policy: {exc}",
                    error_code=INTERNAL_ERROR,
                ) from exc
            existing_link = _select_endpoint_link(
                current_links, preferred_port=self._preferred_ports.get(clean_name)
            )
            if existing_link is not None:
                link_port = existing_link.get("port")
                if isinstance(link_port, int) and not isinstance(link_port, bool):
                    inherited_port = link_port
                link_access = existing_link.get("access")
                if link_access in {"public", "ips", "workspace"}:
                    inherited_access = cast(EndpointAccess, link_access)
                link_sources = existing_link.get("sources")
                if inherited_access == "ips" and isinstance(link_sources, list):
                    inherited_sources = tuple(
                        str(s) for s in link_sources if isinstance(s, str) and s.strip()
                    )
            elif config is None or "endpoint_access" not in config:
                logger.warning(
                    "Existing instance %s for deployment %r has no HTTPS link yet; "
                    "replacement will default to endpoint_access=%r. Pass "
                    "config={'endpoint_access': ...} to override.",
                    current_id,
                    clean_name,
                    inherited_access,
                )

        try:
            cfg = parse_deployment_config(
                config,
                default_region=inherited_region,
                default_gpu_type=inherited_gpu,
                default_gpu_count=inherited_gpu_count,
                default_auth_token=inherited_auth,
                default_port=inherited_port,
                default_endpoint_access=inherited_access,
                default_endpoint_sources=inherited_sources,
            )
        except ValueError as exc:
            raise MlflowException(str(exc), error_code=INVALID_PARAMETER_VALUE) from exc

        # Prevent silent cross-process Bearer auth downgrade when auth_token was originally
        # passed via config (not MLFLOW_RUNCRATE_AUTH_TOKEN).
        if not explicit_auth_provided and inherited_auth is None:
            auth_protected = self._detect_existing_auth_protection(
                instance_id=current_id,
                instance_status=current_status,
                existing_link=existing_link,
            )
            if auth_protected is True:
                raise MlflowException(
                    f"Deployment {clean_name!r} (instance {current_id}) is protected by Bearer "
                    f"token authentication, but no 'auth_token' was supplied in config or "
                    f"{_AUTH_TOKEN_ENV} (tokens passed via config are not persisted across "
                    f"processes). Pass config={{'auth_token': '<token>'}} or set "
                    f"{_AUTH_TOKEN_ENV} to preserve authentication, or explicitly pass "
                    "config={'auth_token': None} to disable Bearer authentication.",
                    error_code=INVALID_PARAMETER_VALUE,
                )
            if auth_protected is None:
                logger.warning(
                    "Could not verify whether existing deployment %r (instance %s) uses Bearer "
                    "token authentication, and neither config['auth_token'] nor %s was set; "
                    "creating replacement without Bearer authentication (endpoint_access=%r). "
                    "Set %s or pass config={'auth_token': ...} to preserve Bearer auth across "
                    "processes.",
                    clean_name,
                    current_id,
                    _AUTH_TOKEN_ENV,
                    cfg.endpoint_access,
                    _AUTH_TOKEN_ENV,
                )

        new_dep = self._provision_instance(
            deployment_name=clean_name,
            model_uri=model_uri,
            flavor=flavor or DEFAULT_FLAVOR,
            cfg=cfg,
        )

        replaced_ids: list[str] = []
        for old_inst in existing:
            old_id = str(old_inst.get("id") or "")
            if not old_id or old_id == new_dep.get("instance_id"):
                continue
            try:
                res = self._client.delete_instance(old_id)
                if not res.ended:
                    logger.warning(
                        "Previous instance %s for deployment %r is within its minimum billing "
                        "window (%s); Runcrate scheduled stop at %s.",
                        old_id,
                        clean_name,
                        res.code,
                        res.paid_until,
                    )
                replaced_ids.append(old_id)
            except RuncrateAPIError as exc:
                logger.warning(
                    "New deployment %r (%s) is live, but failed to delete old instance %s: %s",
                    clean_name,
                    new_dep.get("instance_id"),
                    old_id,
                    exc,
                )

        if replaced_ids:
            new_dep["replaced_instance_ids"] = replaced_ids
        return new_dep

    def delete_deployment(
        self,
        name: str,
        config: dict[str, Any] | None = None,
        endpoint: str | None = None,
    ) -> None:
        """Delete a Runcrate deployment idempotently."""
        del config, endpoint
        try:
            clean_name = validate_deployment_name(name)
        except ValueError as exc:
            raise MlflowException(str(exc), error_code=INVALID_PARAMETER_VALUE) from exc

        existing = self._active_instances_by_deployment().get(clean_name) or []
        for inst in existing:
            inst_id = str(inst.get("id") or "")
            if not inst_id:
                continue
            try:
                res = self._client.delete_instance(inst_id)
            except (RuncrateAPIError, RuncrateAuthError) as exc:
                raise MlflowException(str(exc), error_code=INTERNAL_ERROR) from exc
            if not res.ended:
                logger.warning(
                    "Instance %s for deployment %r is within its minimum billing window (%s); "
                    "Runcrate scheduled automatic stop at %s.",
                    inst_id,
                    clean_name,
                    res.code,
                    res.paid_until,
                )

        self._auth_tokens.pop(clean_name, None)
        self._predict_timeouts.pop(clean_name, None)
        self._preferred_ports.pop(clean_name, None)

    def list_deployments(self, endpoint: str | None = None) -> list[dict[str, Any]]:
        """List all active MLflow deployments running on Runcrate."""
        del endpoint
        grouped = self._active_instances_by_deployment()
        deployments: list[dict[str, Any]] = []
        for dep_name in sorted(grouped.keys()):
            inst = grouped[dep_name][0]
            inst_id = str(inst.get("id") or "")
            link: dict[str, Any] | None = None
            if inst_id and str(inst.get("status") or "").lower() == "running":
                try:
                    links = self._client.list_instance_links(inst_id)
                    link = _select_endpoint_link(
                        links, preferred_port=self._preferred_ports.get(dep_name)
                    )
                except RuncrateAPIError as exc:
                    logger.debug("Could not fetch links for instance %s: %s", inst_id, exc)
            deployments.append(_format_deployment(dep_name, inst, link=link))
        return deployments

    def get_deployment(
        self,
        name: str,
        endpoint: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve details and live HTTPS endpoint URL for a Runcrate deployment."""
        del endpoint
        try:
            clean_name = validate_deployment_name(name)
        except ValueError as exc:
            raise MlflowException(str(exc), error_code=INVALID_PARAMETER_VALUE) from exc

        existing = self._active_instances_by_deployment().get(clean_name)
        if not existing:
            raise MlflowException(
                f"Deployment {clean_name!r} was not found on Runcrate.",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )

        inst = existing[0]
        inst_id = str(inst.get("id") or "")
        link: dict[str, Any] | None = None
        if inst_id:
            try:
                links = self._client.list_instance_links(inst_id)
                link = _select_endpoint_link(
                    links, preferred_port=self._preferred_ports.get(clean_name)
                )
            except RuncrateAPIError as exc:
                logger.debug("Could not fetch links for instance %s: %s", inst_id, exc)

        return _format_deployment(clean_name, inst, link=link)

    def predict(
        self,
        deployment_name: str | None = None,
        inputs: Any = None,
        endpoint: str | None = None,
    ) -> PredictionsResponse:
        """Send inference inputs to the deployment's Runcrate HTTPS ``/invocations`` endpoint."""
        target_name = deployment_name or endpoint
        if not target_name:
            raise MlflowException(
                "Specify either 'deployment_name' or 'endpoint'.",
                error_code=INVALID_PARAMETER_VALUE,
            )

        deployment = self.get_deployment(target_name)
        endpoint_url = deployment.get("endpoint_url")
        if not isinstance(endpoint_url, str) or not endpoint_url:
            raise MlflowException(
                f"Deployment {target_name!r} does not have an active HTTPS endpoint URL "
                f"(instance status: {deployment.get('status')!r}).",
                error_code=INTERNAL_ERROR,
            )

        payload = _serialize_inputs(inputs)
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        token = _clean_auth_token(
            self._auth_tokens.get(target_name) or os.environ.get(_AUTH_TOKEN_ENV)
        )
        if token:
            headers["Authorization"] = f"Bearer {token}"

        timeout = self._predict_timeouts.get(target_name, DEFAULT_PREDICT_TIMEOUT_SECONDS)
        url = f"{endpoint_url.rstrip('/')}/invocations"
        try:
            body_bytes = json.dumps(payload, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise MlflowException(
                f"Could not serialize prediction inputs to JSON: {exc}",
                error_code=INVALID_PARAMETER_VALUE,
            ) from exc

        try:
            response = requests.post(
                url,
                data=body_bytes,
                headers=headers,
                timeout=timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise MlflowException(
                f"Prediction request to {url} failed: {exc}",
                error_code=INTERNAL_ERROR,
            ) from exc

        if 300 <= response.status_code < 400:
            location = response.headers.get("Location", "")
            raise MlflowException(
                f"Prediction endpoint {url} returned unexpected redirect "
                f"(HTTP {response.status_code} -> {location!r}). Programmatic predict() requires "
                "endpoint_access='public' or endpoint_access='ips' allowing this caller's IP.",
                error_code=INTERNAL_ERROR,
            )

        if response.status_code >= 400:
            snippet = (response.text or "").strip()[:300]
            raise MlflowException(
                f"Prediction endpoint {url} returned HTTP {response.status_code}: {snippet}",
                error_code=INTERNAL_ERROR,
            )

        try:
            parsed = response.json()
        except ValueError as exc:
            raise MlflowException(
                f"Prediction endpoint {url} returned non-JSON response.",
                error_code=INTERNAL_ERROR,
            ) from exc

        if isinstance(parsed, dict) and "predictions" in parsed:
            return cast(
                PredictionsResponse,
                PredictionsResponse.from_json(response.text),  # type: ignore[no-untyped-call]
            )
        return PredictionsResponse({"predictions": parsed})


def run_local(
    name: str,
    model_uri: str,
    flavor: str | None = None,
    config: dict[str, Any] | None = None,
) -> None:
    """Serve an MLflow model locally using ``mlflow models serve`` for pre-deploy verification."""
    del flavor
    try:
        validate_deployment_name(name)
        cfg = parse_deployment_config(config)
    except ValueError as exc:
        raise MlflowException(str(exc), error_code=INVALID_PARAMETER_VALUE) from exc

    cmd = [
        sys.executable,
        "-m",
        "mlflow",
        "models",
        "serve",
        "-m",
        model_uri,
        "--host",
        "127.0.0.1",
        "--port",
        str(cfg.port),
        "--workers",
        str(cfg.workers),
        "--env-manager",
        "local",
    ]
    env = os.environ.copy()
    env.update(cfg.env_dict())
    if cfg.mlflow_tracking_uri:
        env["MLFLOW_TRACKING_URI"] = cfg.mlflow_tracking_uri

    try:
        result = subprocess.run(cmd, env=env, check=False)
    except KeyboardInterrupt:
        return
    if result.returncode != 0:
        raise MlflowException(
            f"Local MLflow serving for {name!r} exited with code {result.returncode}.",
            error_code=INTERNAL_ERROR,
        )


def target_help() -> str:
    """Return CLI and API help documentation for the Runcrate MLflow deployment target."""
    return (
        "MLflow deployment plugin for Runcrate (https://www.runcrate.ai), an AI cloud for "
        "on-demand GPU instances.\n\n"
        "Target URI format:\n"
        "  runcrate                Deploy to any available region (lowest matching rate)\n"
        "  runcrate:/<region>      Set a default Runcrate region (e.g. runcrate:/us-east)\n\n"
        "Authentication:\n"
        "  Set RUNCRATE_API_KEY or write your API key to ~/.runcrate/api_key.\n"
        "  Optional: set RUNCRATE_API_URL to override https://www.runcrate.ai/api/v1.\n"
        "  Optional: set MLFLOW_RUNCRATE_AUTH_TOKEN to protect /invocations with Bearer auth.\n\n"
        "Supported config options (-C key=value or config={...}):\n"
        f"  gpu_type                GPU model (default: {DEFAULT_GPU_TYPE}; "
        "e.g. H100, H200, L40S, A100_80G)\n"
        "  instance_type_id        Pin an exact offer ID from GET /api/v1/instances/types\n"
        "  gpu_count               GPUs per instance: 1, 2, 4, or 8 (default: 1)\n"
        "  region                  Region override (e.g. us-east, eu-central)\n"
        "  cpu_cores               Minimum CPU cores\n"
        "  memory                  Minimum RAM in GB\n"
        "  storage                 Root disk size in GB\n"
        "  template                Optional Runcrate OS/ML template ID\n"
        "  storage_id              Runcrate storage volume ID mounted at /workspace\n"
        "  ssh_key_id              Optional Runcrate SSH key ID\n"
        "  include_community       Allow community hosts (default: false)\n"
        "  include_spot            Allow spot instances (default: false)\n"
        "  eea_only                Restrict to EEA-registered hosts (default: false)\n"
        "  max_hourly_rate         Client-side USD/hr cap via live offer catalog\n"
        "  expected_hourly_rate    Server-side 2% price-change guard in USD/hr\n"
        "  max_runtime_minutes     Hard runtime limit before auto-stop\n"
        "  idle_shutdown_minutes   Idle GPU auto-shutdown threshold in minutes\n"
        "  auto_stop_action        'terminate' (default) or 'pause' (requires storage_id)\n"
        f"  port                    Serving port (default: {DEFAULT_SERVING_PORT})\n"
        "  workers                 MLflow server worker count (default: 1)\n"
        "  endpoint_access         HTTPS link access: 'public' (default), 'ips', or 'workspace'\n"
        "  endpoint_sources        Comma-separated or JSON CIDRs (for endpoint_access='ips')\n"
        "  auth_token              Bearer token for /invocations (via encrypted env_vars)\n"
        "  mlflow_tracking_uri     Remote MLflow Tracking URI for runs:/ or models:/ models\n"
        "  mlflow_version          Pin MLflow version installed on the GPU instance\n"
        "  extra_pip_packages      Extra pip packages (list or comma-separated)\n"
        "  install_model_deps      Install model requirements.txt on boot (default: true)\n"
        "  use_system_python       Use system python3 instead of a venv (default: false)\n"
        "  env_vars                Extra encrypted env vars (dict or JSON object)\n"
        "  wait_ready              Wait for /ping readiness before returning (default: true)\n"
        "  ready_timeout_seconds   Readiness timeout in seconds (default: 600)\n"
        "  poll_interval_seconds   Status/readiness poll interval in seconds (default: 5)\n"
        "  predict_timeout_seconds HTTP timeout for /invocations requests (default: 120)\n"
        "  cleanup_on_failure      Delete newly created instance on boot failure (default: true)\n"
        "  allow_port_mapped       Allow port-mapped/container offers (default: true)\n"
    )
