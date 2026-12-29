"""Configuration parsing and validation for Runcrate MLflow deployments."""

from __future__ import annotations

import ipaddress
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

ALLOWED_GPU_COUNTS: frozenset[int] = frozenset({1, 2, 4, 8})
# Ports Runcrate reserves for SSH and platform services (src/lib/port-rules.ts).
RESERVED_INSTANCE_PORTS: frozenset[int] = frozenset({22, 7681, 10010, 10011, 25443})
# Ports published by port-mapped hosts and containers for HTTPS links (src/lib/machine-access.ts).
PORT_MAPPED_LINK_PORTS: frozenset[int] = frozenset({3000, 5000, 7860, 8000, 8080, 8888})

DEFAULT_GPU_TYPE = "H100"
DEFAULT_SERVING_PORT = 5000
DEFAULT_WORKERS = 1
DEFAULT_READY_TIMEOUT_SECONDS = 600.0
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_PREDICT_TIMEOUT_SECONDS = 120.0

_ENV_KEY_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
_MAX_ENV_KEY_LENGTH = 128
_MAX_ENV_VALUE_BYTES = 32_768
_MAX_USER_ENV_VARS = 195
_MAX_USER_ENV_TOTAL_BYTES = 60_000
_MAX_ENDPOINT_SOURCES = 20
_RESERVED_ENV_PREFIXES = ("RUNCRATE_", "MLFLOW_RUNCRATE_")
_SAFE_PIP_SPEC_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._\[\],<>=!~+@:/-]{0,255}\Z")
_SAFE_VERSION_RE = re.compile(r"\A[0-9][A-Za-z0-9._+-]{0,63}\Z")
_MAX_REGION_LENGTH = 100
_MIN_RUNTIME_MINUTES = 5
_MAX_RUNTIME_MINUTES = 10_080
_MIN_IDLE_SHUTDOWN_MINUTES = 5
_MAX_IDLE_SHUTDOWN_MINUTES = 1_440

EndpointAccess = Literal["public", "ips", "workspace"]
AutoStopAction = Literal["terminate", "pause"]

KNOWN_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "gpu_type",
        "instance_type_id",
        "gpu_count",
        "region",
        "cpu_cores",
        "memory",
        "storage",
        "template",
        "storage_id",
        "ssh_key_id",
        "include_community",
        "include_spot",
        "eea_only",
        "max_hourly_rate",
        "expected_hourly_rate",
        "max_runtime_minutes",
        "idle_shutdown_minutes",
        "auto_stop_action",
        "port",
        "workers",
        "endpoint_access",
        "endpoint_sources",
        "auth_token",
        "mlflow_tracking_uri",
        "mlflow_version",
        "extra_pip_packages",
        "install_model_deps",
        "use_system_python",
        "env_vars",
        "wait_ready",
        "ready_timeout_seconds",
        "poll_interval_seconds",
        "predict_timeout_seconds",
        "cleanup_on_failure",
        "allow_port_mapped",
    }
)


@dataclass(frozen=True)
class DeploymentConfig:
    """Validated deployment configuration for a Runcrate GPU inference instance."""

    gpu_type: str | None = DEFAULT_GPU_TYPE
    instance_type_id: str | None = None
    gpu_count: int = 1
    region: str | None = None
    cpu_cores: int | None = None
    memory: int | None = None
    storage: int | None = None
    template: str | None = None
    storage_id: str | None = None
    ssh_key_id: str | None = None
    include_community: bool = False
    include_spot: bool = False
    eea_only: bool = False
    max_hourly_rate: float | None = None
    expected_hourly_rate: float | None = None
    max_runtime_minutes: int | None = None
    idle_shutdown_minutes: int | None = None
    auto_stop_action: AutoStopAction = "terminate"
    port: int = DEFAULT_SERVING_PORT
    workers: int = DEFAULT_WORKERS
    endpoint_access: EndpointAccess = "public"
    endpoint_sources: tuple[str, ...] = ()
    auth_token: str | None = None
    mlflow_tracking_uri: str | None = None
    mlflow_version: str | None = None
    extra_pip_packages: tuple[str, ...] = ()
    install_model_deps: bool = True
    use_system_python: bool = False
    env_vars: tuple[tuple[str, str], ...] = ()
    wait_ready: bool = True
    ready_timeout_seconds: float = DEFAULT_READY_TIMEOUT_SECONDS
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS
    predict_timeout_seconds: float = DEFAULT_PREDICT_TIMEOUT_SECONDS
    cleanup_on_failure: bool = True
    allow_port_mapped: bool = True

    def env_dict(self) -> dict[str, str]:
        """Return user-supplied environment variables as a plain dict."""
        return dict(self.env_vars)

    def requires_direct_vm(self, *, uploading_local_model: bool = False) -> bool:
        """Whether this configuration requires a firewall-managed non-port-mapped VM."""
        if uploading_local_model:
            return True
        if self.endpoint_access != "public":
            return True
        return self.port not in PORT_MAPPED_LINK_PORTS


def validate_region(region: str) -> str:
    """Validate a Runcrate region code or display name (e.g. ``us-east``, ``de/fra/2``)."""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in region):
        raise ValueError(f"Invalid region {region!r}: contains disallowed control characters.")
    cleaned = region.strip()
    if not cleaned or len(cleaned) > _MAX_REGION_LENGTH:
        raise ValueError(
            f"Invalid region {region!r}: must be a non-empty string up to "
            f"{_MAX_REGION_LENGTH} characters."
        )
    if ".." in cleaned:
        raise ValueError(f"Invalid region {region!r}: contains disallowed characters.")
    return cleaned


def _parse_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"{field} must be a boolean (got {value!r}).")


def _parse_positive_int(
    value: Any,
    field: str,
    *,
    minimum: int = 1,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer (got bool {value!r}).")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        parsed = int(value.strip())
    else:
        raise ValueError(f"{field} must be an integer (got {value!r}).")
    if parsed < minimum:
        raise ValueError(f"{field} must be >= {minimum} (got {parsed}).")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{field} must be <= {maximum} (got {parsed}).")
    return parsed


def _parse_positive_float(
    value: Any,
    field: str,
    *,
    minimum: float = 0.0,
    strict_gt: bool = True,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number (got bool {value!r}).")
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        try:
            parsed = float(value.strip())
        except ValueError as exc:
            raise ValueError(f"{field} must be a number (got {value!r}).") from exc
    else:
        raise ValueError(f"{field} must be a number (got {value!r}).")
    if not math.isfinite(parsed):
        raise ValueError(f"{field} must be finite (got {value!r}).")
    if strict_gt and parsed <= minimum:
        raise ValueError(f"{field} must be > {minimum} (got {parsed}).")
    if not strict_gt and parsed < minimum:
        raise ValueError(f"{field} must be >= {minimum} (got {parsed}).")
    return parsed


def _parse_optional_str(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string (got {type(value).__name__}).")
    stripped = value.strip()
    if not stripped:
        return None
    if "\x00" in stripped or "\n" in stripped or "\r" in stripped:
        raise ValueError(f"{field} must not contain NUL or newline characters.")
    return stripped


def _parse_string_list(value: Any, field: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        trimmed = value.strip()
        if not trimmed:
            return []
        if trimmed.startswith("["):
            try:
                decoded = json.loads(trimmed)
            except ValueError as exc:
                raise ValueError(f"{field} contains invalid JSON list: {exc}") from exc
            if not isinstance(decoded, list) or not all(isinstance(x, str) for x in decoded):
                raise ValueError(f"{field} JSON must be a list of strings.")
            return [item.strip() for item in decoded if item.strip()]
        return [item.strip() for item in trimmed.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError(f"{field} items must be strings (got {type(item).__name__}).")
            stripped = item.strip()
            if stripped:
                out.append(stripped)
        return out
    raise ValueError(f"{field} must be a list of strings or comma-separated string.")


def _parse_cidrs(value: Any, field: str) -> tuple[str, ...]:
    items = _parse_string_list(value, field)
    normalized: list[str] = []
    for raw in items:
        try:
            net = ipaddress.ip_network(raw, strict=True)
        except ValueError as exc:
            raise ValueError(
                f"{field}: invalid strict IP address or CIDR {raw!r} "
                "(host bits must not be set on network CIDRs)."
            ) from exc
        if net.prefixlen == 0:
            raise ValueError(
                f"{field}: wildcard CIDR {raw!r} is not allowed; use endpoint_access='public'."
            )
        text = str(net)
        if text not in normalized:
            normalized.append(text)
    if len(normalized) > _MAX_ENDPOINT_SOURCES:
        raise ValueError(
            f"{field}: at most {_MAX_ENDPOINT_SOURCES} CIDR sources are supported."
        )
    return tuple(normalized)


def _parse_pip_packages(value: Any) -> tuple[str, ...]:
    raw_items = _parse_string_list(value, "extra_pip_packages")
    validated: list[str] = []
    for pkg in raw_items:
        if pkg.startswith("-") or not _SAFE_PIP_SPEC_RE.match(pkg):
            raise ValueError(
                f"extra_pip_packages: invalid package requirement {pkg!r}. "
                "Provide PEP 508 package specifiers without pip CLI flags."
            )
        validated.append(pkg)
    return tuple(validated)


def _parse_env_vars(value: Any) -> tuple[tuple[str, str], ...]:
    if value is None:
        return ()
    raw: Any = value
    if isinstance(raw, str):
        trimmed = raw.strip()
        if not trimmed:
            return ()
        try:
            raw = json.loads(trimmed)
        except ValueError as exc:
            raise ValueError(
                "env_vars string must be valid JSON object or array of {key, value} objects."
            ) from exc

    entries: list[tuple[Any, Any]] = []
    if isinstance(raw, Mapping):
        entries = list(raw.items())
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, Mapping) or "key" not in item or "value" not in item:
                raise ValueError(
                    "env_vars list entries must be objects with 'key' and 'value' fields."
                )
            entries.append((item["key"], item["value"]))
    else:
        raise ValueError("env_vars must be a mapping or list of {'key', 'value'} objects.")

    if len(entries) > _MAX_USER_ENV_VARS:
        raise ValueError(f"env_vars can contain at most {_MAX_USER_ENV_VARS} user variables.")

    seen: set[str] = set()
    parsed: list[tuple[str, str]] = []
    total_bytes = 0
    for key, val in entries:
        if not isinstance(key, str) or not key:
            raise ValueError("env_vars keys must be non-empty strings.")
        if len(key) > _MAX_ENV_KEY_LENGTH or not _ENV_KEY_RE.match(key):
            raise ValueError(
                f"env_vars: invalid variable name {key!r} "
                "(must match ^[A-Za-z_][A-Za-z0-9_]*$ and be <= 128 chars)."
            )
        for prefix in _RESERVED_ENV_PREFIXES:
            if key.startswith(prefix):
                raise ValueError(
                    f"env_vars: variable name {key!r} uses reserved prefix {prefix!r}."
                )
        if key in seen:
            raise ValueError(f"env_vars: duplicate variable name {key!r}.")
        if not isinstance(val, str):
            raise ValueError(f"env_vars: value for {key!r} must be a string.")
        if "\x00" in val:
            raise ValueError(f"env_vars: value for {key!r} must not contain NUL characters.")
        val_bytes = len(val.encode("utf-8"))
        if val_bytes > _MAX_ENV_VALUE_BYTES:
            raise ValueError(f"env_vars: value for {key!r} exceeds 32 KB limit.")
        total_bytes += len(key.encode("utf-8")) + val_bytes
        if total_bytes > _MAX_USER_ENV_TOTAL_BYTES:
            raise ValueError(
                f"env_vars: combined names and values exceed {_MAX_USER_ENV_TOTAL_BYTES} bytes."
            )
        seen.add(key)
        parsed.append((key, val))

    return tuple(parsed)


def parse_deployment_config(
    config: Mapping[str, Any] | None = None,
    *,
    default_region: str | None = None,
    default_gpu_type: str | None = DEFAULT_GPU_TYPE,
    default_gpu_count: int = 1,
    default_auth_token: str | None = None,
    default_port: int = DEFAULT_SERVING_PORT,
    default_endpoint_access: EndpointAccess = "public",
    default_endpoint_sources: tuple[str, ...] = (),
) -> DeploymentConfig:
    """Parse and validate deployment config from Python kwargs or MLflow CLI ``-C`` strings."""
    raw = dict(config or {})

    unknown = sorted(set(raw.keys()) - KNOWN_CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown Runcrate deployment config key(s): {', '.join(unknown)}. "
            "Run `mlflow deployments help -t runcrate` to view supported options."
        )

    instance_type_id = _parse_optional_str(raw.get("instance_type_id"), "instance_type_id")
    if "gpu_type" in raw and raw["gpu_type"] is not None:
        gpu_type = _parse_optional_str(raw["gpu_type"], "gpu_type")
    elif instance_type_id is not None:
        gpu_type = None
    else:
        gpu_type = default_gpu_type

    if not gpu_type and not instance_type_id:
        raise ValueError("Provide either 'gpu_type' or 'instance_type_id'.")

    gpu_count = (
        _parse_positive_int(raw["gpu_count"], "gpu_count", minimum=1, maximum=8)
        if raw.get("gpu_count") is not None
        else default_gpu_count
    )
    if gpu_count not in ALLOWED_GPU_COUNTS:
        raise ValueError(
            f"gpu_count must be one of {sorted(ALLOWED_GPU_COUNTS)} (got {gpu_count})."
        )

    raw_region = raw.get("region")
    region = (
        validate_region(raw_region)
        if isinstance(raw_region, str) and raw_region.strip()
        else (validate_region(default_region) if default_region else None)
    )
    if raw_region is not None and not isinstance(raw_region, str):
        raise ValueError("region must be a string.")

    cpu_cores = (
        _parse_positive_int(raw["cpu_cores"], "cpu_cores")
        if raw.get("cpu_cores") is not None
        else None
    )
    memory = (
        _parse_positive_int(raw["memory"], "memory") if raw.get("memory") is not None else None
    )
    storage = (
        _parse_positive_int(raw["storage"], "storage") if raw.get("storage") is not None else None
    )
    template = _parse_optional_str(raw.get("template"), "template")
    storage_id = _parse_optional_str(raw.get("storage_id"), "storage_id")
    ssh_key_id = _parse_optional_str(raw.get("ssh_key_id"), "ssh_key_id")

    include_community = (
        _parse_bool(raw["include_community"], "include_community")
        if raw.get("include_community") is not None
        else False
    )
    include_spot = (
        _parse_bool(raw["include_spot"], "include_spot")
        if raw.get("include_spot") is not None
        else False
    )
    eea_only = (
        _parse_bool(raw["eea_only"], "eea_only") if raw.get("eea_only") is not None else False
    )

    max_hourly_rate = (
        _parse_positive_float(raw["max_hourly_rate"], "max_hourly_rate")
        if raw.get("max_hourly_rate") is not None
        else None
    )
    expected_hourly_rate = (
        _parse_positive_float(raw["expected_hourly_rate"], "expected_hourly_rate")
        if raw.get("expected_hourly_rate") is not None
        else None
    )
    max_runtime_minutes = (
        _parse_positive_int(
            raw["max_runtime_minutes"],
            "max_runtime_minutes",
            minimum=_MIN_RUNTIME_MINUTES,
            maximum=_MAX_RUNTIME_MINUTES,
        )
        if raw.get("max_runtime_minutes") is not None
        else None
    )
    idle_shutdown_minutes = (
        _parse_positive_int(
            raw["idle_shutdown_minutes"],
            "idle_shutdown_minutes",
            minimum=_MIN_IDLE_SHUTDOWN_MINUTES,
            maximum=_MAX_IDLE_SHUTDOWN_MINUTES,
        )
        if raw.get("idle_shutdown_minutes") is not None
        else None
    )

    raw_auto_stop = _parse_optional_str(raw.get("auto_stop_action"), "auto_stop_action")
    auto_stop_action: AutoStopAction
    if raw_auto_stop is None:
        auto_stop_action = "terminate"
    elif raw_auto_stop in {"terminate", "pause"}:
        auto_stop_action = raw_auto_stop  # type: ignore[assignment]
    else:
        raise ValueError("auto_stop_action must be 'terminate' or 'pause'.")
    if auto_stop_action == "pause" and not storage_id:
        raise ValueError("auto_stop_action='pause' requires 'storage_id'.")

    port = (
        _parse_positive_int(raw["port"], "port", minimum=1, maximum=65535)
        if raw.get("port") is not None
        else default_port
    )
    if port in RESERVED_INSTANCE_PORTS:
        raise ValueError(
            f"port {port} is reserved by Runcrate and cannot be used for model serving."
        )

    workers = (
        _parse_positive_int(raw["workers"], "workers", minimum=1, maximum=32)
        if raw.get("workers") is not None
        else DEFAULT_WORKERS
    )

    raw_access = _parse_optional_str(raw.get("endpoint_access"), "endpoint_access")
    endpoint_access: EndpointAccess
    if raw_access is None:
        endpoint_access = default_endpoint_access
    elif raw_access in {"public", "ips", "workspace"}:
        endpoint_access = raw_access  # type: ignore[assignment]
    else:
        raise ValueError("endpoint_access must be 'public', 'ips', or 'workspace'.")

    if "endpoint_sources" in raw and raw["endpoint_sources"] is not None:
        endpoint_sources = _parse_cidrs(raw["endpoint_sources"], "endpoint_sources")
    elif endpoint_access == "ips" and default_endpoint_sources:
        endpoint_sources = _parse_cidrs(list(default_endpoint_sources), "endpoint_sources")
    else:
        endpoint_sources = ()
    if endpoint_access == "ips" and not endpoint_sources:
        raise ValueError("endpoint_access='ips' requires non-empty 'endpoint_sources' CIDRs.")
    if endpoint_access != "ips" and endpoint_sources:
        raise ValueError("'endpoint_sources' can only be set when endpoint_access='ips'.")

    if "auth_token" in raw:
        auth_token = _parse_optional_str(raw["auth_token"], "auth_token")
    else:
        auth_token = _parse_optional_str(default_auth_token, "auth_token")

    mlflow_tracking_uri = _parse_optional_str(
        raw.get("mlflow_tracking_uri"), "mlflow_tracking_uri"
    )
    mlflow_version = _parse_optional_str(raw.get("mlflow_version"), "mlflow_version")
    if mlflow_version is not None and not _SAFE_VERSION_RE.match(mlflow_version):
        raise ValueError(
            f"Invalid mlflow_version {mlflow_version!r}: "
            "provide a PEP 440 version such as '2.22.0'."
        )

    extra_pip_packages = _parse_pip_packages(raw.get("extra_pip_packages"))
    install_model_deps = (
        _parse_bool(raw["install_model_deps"], "install_model_deps")
        if raw.get("install_model_deps") is not None
        else True
    )
    use_system_python = (
        _parse_bool(raw["use_system_python"], "use_system_python")
        if raw.get("use_system_python") is not None
        else False
    )
    env_vars = _parse_env_vars(raw.get("env_vars"))

    wait_ready = (
        _parse_bool(raw["wait_ready"], "wait_ready") if raw.get("wait_ready") is not None else True
    )
    ready_timeout_seconds = (
        _parse_positive_float(raw["ready_timeout_seconds"], "ready_timeout_seconds")
        if raw.get("ready_timeout_seconds") is not None
        else DEFAULT_READY_TIMEOUT_SECONDS
    )
    poll_interval_seconds = (
        _parse_positive_float(
            raw["poll_interval_seconds"],
            "poll_interval_seconds",
            minimum=0.05,
            strict_gt=False,
        )
        if raw.get("poll_interval_seconds") is not None
        else DEFAULT_POLL_INTERVAL_SECONDS
    )
    predict_timeout_seconds = (
        _parse_positive_float(raw["predict_timeout_seconds"], "predict_timeout_seconds")
        if raw.get("predict_timeout_seconds") is not None
        else DEFAULT_PREDICT_TIMEOUT_SECONDS
    )
    cleanup_on_failure = (
        _parse_bool(raw["cleanup_on_failure"], "cleanup_on_failure")
        if raw.get("cleanup_on_failure") is not None
        else True
    )
    allow_port_mapped = (
        _parse_bool(raw["allow_port_mapped"], "allow_port_mapped")
        if raw.get("allow_port_mapped") is not None
        else True
    )

    return DeploymentConfig(
        gpu_type=gpu_type,
        instance_type_id=instance_type_id,
        gpu_count=gpu_count,
        region=region,
        cpu_cores=cpu_cores,
        memory=memory,
        storage=storage,
        template=template,
        storage_id=storage_id,
        ssh_key_id=ssh_key_id,
        include_community=include_community,
        include_spot=include_spot,
        eea_only=eea_only,
        max_hourly_rate=max_hourly_rate,
        expected_hourly_rate=expected_hourly_rate,
        max_runtime_minutes=max_runtime_minutes,
        idle_shutdown_minutes=idle_shutdown_minutes,
        auto_stop_action=auto_stop_action,
        port=port,
        workers=workers,
        endpoint_access=endpoint_access,
        endpoint_sources=endpoint_sources,
        auth_token=auth_token,
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_version=mlflow_version,
        extra_pip_packages=extra_pip_packages,
        install_model_deps=install_model_deps,
        use_system_python=use_system_python,
        env_vars=env_vars,
        wait_ready=wait_ready,
        ready_timeout_seconds=ready_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        predict_timeout_seconds=predict_timeout_seconds,
        cleanup_on_failure=cleanup_on_failure,
        allow_port_mapped=allow_port_mapped,
    )
