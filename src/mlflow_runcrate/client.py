"""Hardened HTTP client for the Runcrate public v1 API."""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
import weakref
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import requests
from requests.adapters import HTTPAdapter

from mlflow_runcrate._version import __version__
from mlflow_runcrate.config import PORT_MAPPED_LINK_PORTS

logger = logging.getLogger(__name__)

DEFAULT_API_URL = "https://www.runcrate.ai/api/v1"
DEFAULT_API_KEY_FILE = "~/.runcrate/api_key"
DEFAULT_READ_TIMEOUT_SECONDS = 30.0
DEFAULT_LAUNCH_TIMEOUT_SECONDS = 125.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 1.0
DEFAULT_MAX_RETRY_WAIT_SECONDS = 15.0

_LOCALHOST_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_DEFAULT_CONTAINER_LINK_PORTS = sorted(PORT_MAPPED_LINK_PORTS)
# EU-27 + Iceland, Liechtenstein, Norway (Runcrate server-side RIR checks remain authoritative).
_EEA_COUNTRY_NAMES: frozenset[str] = frozenset(
    {
        "austria",
        "belgium",
        "bulgaria",
        "croatia",
        "cyprus",
        "czech republic",
        "czechia",
        "denmark",
        "estonia",
        "finland",
        "france",
        "germany",
        "greece",
        "hungary",
        "iceland",
        "ireland",
        "italy",
        "latvia",
        "liechtenstein",
        "lithuania",
        "luxembourg",
        "malta",
        "netherlands",
        "norway",
        "poland",
        "portugal",
        "romania",
        "slovakia",
        "slovenia",
        "spain",
        "sweden",
    }
)
_EEA_ISO_CODES: frozenset[str] = frozenset(
    {
        "at", "be", "bg", "hr", "cy", "cz", "dk", "ee", "fi", "fr",
        "de", "gr", "hu", "is", "ie", "it", "lv", "li", "lt", "lu",
        "mt", "nl", "no", "pl", "pt", "ro", "sk", "si", "es", "se",
    }
)


class RuncrateError(RuntimeError):
    """Base exception for Runcrate API client failures."""


class RuncrateAuthError(RuncrateError):
    """Raised when no valid Runcrate API key can be resolved."""


class RuncrateAPIError(RuncrateError):
    """Raised when the Runcrate API returns an error or transport failure."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        details: Any = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.details = details
        self.retry_after = retry_after


@dataclass(frozen=True)
class DeleteResult:
    """Result of ``DELETE /api/v1/instances/{id}``."""

    instance_id: str
    ended: bool
    status_code: int
    code: str | None = None
    paid_until: str | None = None
    message: str | None = None


@dataclass(frozen=True)
class ExecResult:
    """Result of ``POST /api/v1/instances/{id}/exec``."""

    exit_code: int
    output: str


def normalize_api_url(api_url: str | None, *, allow_insecure_http: bool = False) -> str:
    """Validate and normalize the Runcrate v1 API base URL."""
    raw = (api_url or os.environ.get("RUNCRATE_API_URL") or DEFAULT_API_URL).strip()
    if not raw:
        raw = DEFAULT_API_URL
    parsed = urlparse(raw)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise ValueError(
            f"Invalid Runcrate API URL {raw!r}: expected an https:// URL with a hostname."
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Runcrate API URL must not embed credentials.")
    if parsed.query or parsed.fragment:
        raise ValueError("Runcrate API URL must not contain query parameters or fragments.")
    if parsed.scheme == "http":
        host = parsed.hostname.lower()
        if not allow_insecure_http and host not in _LOCALHOST_HOSTS:
            raise ValueError(
                f"Refusing insecure http:// Runcrate API URL {raw!r}; use https://."
            )
    return raw.rstrip("/")


def resolve_api_key(
    api_key: str | None = None,
    api_key_file: str | None = None,
) -> str:
    """Resolve the Runcrate API key from explicit arg, ``RUNCRATE_API_KEY``, or key file."""
    if api_key is not None:
        cleaned = api_key.strip()
        if cleaned:
            return cleaned
        raise RuncrateAuthError("Explicit Runcrate API key is empty.")

    env_key = os.environ.get("RUNCRATE_API_KEY", "").strip()
    if env_key:
        return env_key

    key_path = Path(api_key_file or DEFAULT_API_KEY_FILE).expanduser()
    if key_path.is_file():
        file_key = key_path.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key

    raise RuncrateAuthError(
        "Runcrate API key not found. Set RUNCRATE_API_KEY or write your key to "
        f"{DEFAULT_API_KEY_FILE} (create a key at https://www.runcrate.ai/dashboard/api-keys)."
    )


def _encode_path_segment(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string.")
    if "/" in value or "\\" in value or ".." in value or "\x00" in value:
        raise ValueError(f"{field} contains disallowed path characters: {value!r}")
    return quote(value, safe="")


def _parse_retry_after(header_value: str | None) -> int | None:
    if not header_value:
        return None
    stripped = header_value.strip()
    if stripped.isdigit():
        return max(0, int(stripped))
    try:
        dt = parsedate_to_datetime(stripped)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = (dt - datetime.now(timezone.utc)).total_seconds()
    return max(0, int(math.ceil(delta)))


def _parse_error_response(response: requests.Response) -> tuple[str, str | None, Any]:
    try:
        payload = response.json()
    except ValueError:
        text = (response.text or "").strip()
        return text[:300] or f"HTTP {response.status_code}", None, None

    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            message = str(err.get("message") or f"HTTP {response.status_code}")
            code = str(err["code"]) if err.get("code") is not None else None
            return message, code, err.get("details")
        if isinstance(err, str) and err.strip():
            return err.strip(), None, None
        if isinstance(payload.get("message"), str):
            return payload["message"], None, None
    return f"HTTP {response.status_code}", None, None


def _is_port_mapped_offer(offer: dict[str, Any]) -> bool:
    if offer.get("deployment_type") == "container":
        return True
    return bool(offer.get("port_mapped"))


def _is_eea_offer(offer: dict[str, Any]) -> bool:
    """Best-effort client-side EEA check using ``location`` / ``region`` (fail-closed)."""
    location = offer.get("location")
    if isinstance(location, str) and location.strip():
        tail = location.rsplit(",", 1)[-1].strip()
        tail = tail.split("(", 1)[0].strip()
        tail = re.sub(r"\s+\d+\Z", "", tail).lower()
        if tail in _EEA_COUNTRY_NAMES:
            return True
    region = offer.get("region")
    if isinstance(region, str) and "/" in region:
        prefix = region.split("/", 1)[0].strip().lower()
        if prefix in _EEA_ISO_CODES:
            return True
    return False


class _ThreadSessionHolder:
    """Owns one thread's ``requests.Session`` and closes it cleanly on exit."""

    def __init__(self, session: requests.Session) -> None:
        self.session = session
        self.closed = False
        self._finalizer = weakref.finalize(self, session.close)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._finalizer()


class RuncrateClient:
    """Thread-safe REST client for the Runcrate public ``/api/v1`` API."""

    def __init__(
        self,
        api_key: str | None = None,
        api_key_file: str | None = None,
        api_url: str | None = None,
        *,
        timeout: float = DEFAULT_READ_TIMEOUT_SECONDS,
        launch_timeout: float = DEFAULT_LAUNCH_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        max_retry_wait: float = DEFAULT_MAX_RETRY_WAIT_SECONDS,
        allow_insecure_http: bool = False,
    ) -> None:
        self._explicit_api_key = api_key
        self._api_key_file = api_key_file
        self._api_url = normalize_api_url(api_url, allow_insecure_http=allow_insecure_http)
        self._timeout = float(timeout)
        self._launch_timeout = float(launch_timeout)
        self._max_retries = max(0, int(max_retries))
        self._retry_backoff = max(0.0, float(retry_backoff))
        self._max_retry_wait = max(0.0, float(max_retry_wait))

        self._local = threading.local()
        self._sessions_lock = threading.Lock()
        self._holders: weakref.WeakSet[_ThreadSessionHolder] = weakref.WeakSet()

    def __enter__(self) -> RuncrateClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def api_url(self) -> str:
        return self._api_url

    def _get_session(self) -> requests.Session:
        holder: _ThreadSessionHolder | None = getattr(self._local, "holder", None)
        if holder is None or holder.closed:
            session = requests.Session()
            adapter = HTTPAdapter(pool_connections=8, pool_maxsize=16)
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            holder = _ThreadSessionHolder(session)
            self._local.holder = holder
            with self._sessions_lock:
                self._holders.add(holder)
        return holder.session

    def close(self) -> None:
        """Close all HTTP sessions opened by this client."""
        with self._sessions_lock:
            holders = list(self._holders)
            self._holders.clear()
        self._local.holder = None
        for holder in holders:
            holder.close()

    def get_api_key(self) -> str:
        """Resolve the active Runcrate API key."""
        return resolve_api_key(self._explicit_api_key, self._api_key_file)

    def request_raw(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        retry_on_5xx: bool | None = None,
    ) -> tuple[int, Any]:
        """Execute an API call and return ``(status_code, unwrapped_data)``."""
        upper_method = method.upper()
        allow_retry = retry_on_5xx if retry_on_5xx is not None else upper_method != "POST"
        req_timeout = timeout if timeout is not None else self._timeout
        req_headers: dict[str, str] = {
            "Authorization": f"Bearer {self.get_api_key()}",
            "Accept": "application/json",
            "User-Agent": f"mlflow-runcrate-deploy/{__version__}",
        }
        if body is not None:
            req_headers["Content-Type"] = "application/json"
        if headers:
            req_headers.update(headers)

        url = f"{self._api_url}{path}"
        session = self._get_session()

        for attempt in range(self._max_retries + 1):
            try:
                response = session.request(
                    upper_method,
                    url,
                    headers=req_headers,
                    params=params,
                    json=body,
                    timeout=req_timeout,
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                if not allow_retry or attempt == self._max_retries:
                    raise RuncrateAPIError(
                        f"Runcrate API {upper_method} {path} network error: {exc}"
                    ) from exc
                delay = min(self._retry_backoff * (attempt + 1), self._max_retry_wait)
                logger.warning(
                    "Runcrate API %s %s transient network error (%s); retrying in %.1fs",
                    upper_method,
                    path,
                    exc,
                    delay,
                )
                time.sleep(delay)
                continue

            if 300 <= response.status_code < 400:
                location = response.headers.get("Location", "")
                raise RuncrateAPIError(
                    f"Runcrate API {upper_method} {path} returned unexpected redirect "
                    f"({response.status_code}) to {location!r}",
                    status_code=response.status_code,
                    code="unexpected_redirect",
                )

            if response.status_code < 400:
                if response.status_code == 204 or not response.content:
                    return response.status_code, None
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise RuncrateAPIError(
                        f"Runcrate API {upper_method} {path} returned invalid JSON",
                        status_code=response.status_code,
                    ) from exc
                data = payload.get("data") if isinstance(payload, dict) else payload
                return response.status_code, data

            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            should_retry = allow_retry and (
                response.status_code == 429 or response.status_code >= 500
            )
            if (
                should_retry
                and retry_after is not None
                and float(retry_after) > self._max_retry_wait
            ):
                should_retry = False

            if not should_retry or attempt == self._max_retries:
                message, code, details = _parse_error_response(response)
                raise RuncrateAPIError(
                    f"Runcrate API {upper_method} {path} failed "
                    f"({response.status_code}): {message}",
                    status_code=response.status_code,
                    code=code,
                    details=details,
                    retry_after=retry_after,
                )

            delay = (
                float(retry_after)
                if retry_after is not None
                else min(self._retry_backoff * (attempt + 1), self._max_retry_wait)
            )
            time.sleep(delay)

        raise AssertionError("unreachable")  # pragma: no cover

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        retry_on_5xx: bool | None = None,
    ) -> Any:
        """Execute an API call and return the unwrapped ``data`` field."""
        _, data = self.request_raw(
            method,
            path,
            params=params,
            body=body,
            headers=headers,
            timeout=timeout,
            retry_on_5xx=retry_on_5xx,
        )
        return data

    # ------------------------------------------------------------------ instances

    def list_instances(self, *, search: str | None = None) -> list[dict[str, Any]]:
        """Call ``GET /api/v1/instances``."""
        params = {"search": search} if search else None
        data = self.request("GET", "/instances", params=params)
        if not isinstance(data, list):
            raise RuncrateAPIError("Unexpected non-list response from GET /instances.")
        return [item for item in data if isinstance(item, dict)]

    def get_instance(self, instance_id: str) -> dict[str, Any]:
        """Call ``GET /api/v1/instances/{id}``."""
        seg = _encode_path_segment(instance_id, "instance_id")
        data = self.request("GET", f"/instances/{seg}")
        if not isinstance(data, dict):
            raise RuncrateAPIError(f"Unexpected response from GET /instances/{instance_id}.")
        return data

    def get_instance_status(self, instance_id: str) -> dict[str, Any]:
        """Call ``GET /api/v1/instances/{id}/status``."""
        seg = _encode_path_segment(instance_id, "instance_id")
        data = self.request("GET", f"/instances/{seg}/status")
        if not isinstance(data, dict):
            raise RuncrateAPIError(f"Unexpected response from GET /instances/{instance_id}/status.")
        return data

    def create_instance(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call ``POST /api/v1/instances`` without automatic retries."""
        data = self.request(
            "POST",
            "/instances",
            body=payload,
            timeout=self._launch_timeout,
            retry_on_5xx=False,
        )
        if not isinstance(data, dict):
            raise RuncrateAPIError("Unexpected response from POST /instances.")
        return data

    def delete_instance(self, instance_id: str) -> DeleteResult:
        """Call ``DELETE /api/v1/instances/{id}``, handling 204, 404, and 202 PAID_WINDOW."""
        seg = _encode_path_segment(instance_id, "instance_id")
        try:
            status_code, data = self.request_raw(
                "DELETE",
                f"/instances/{seg}",
                timeout=self._launch_timeout,
            )
        except RuncrateAPIError as exc:
            if exc.status_code == 404:
                return DeleteResult(
                    instance_id=instance_id,
                    ended=True,
                    status_code=404,
                    code="not_found",
                    message="Instance already terminated or not found.",
                )
            raise

        if status_code == 202 and isinstance(data, dict):
            return DeleteResult(
                instance_id=instance_id,
                ended=bool(data.get("ended", False)),
                status_code=202,
                code=str(data["code"]) if data.get("code") is not None else "PAID_WINDOW",
                paid_until=(
                    str(data["paid_until"]) if data.get("paid_until") is not None else None
                ),
                message=str(data["message"]) if data.get("message") is not None else None,
            )

        return DeleteResult(instance_id=instance_id, ended=True, status_code=status_code)

    def list_instance_types(
        self,
        *,
        gpu_type: str | None = None,
        gpu_count: int | None = None,
        region: str | None = None,
        include_community: bool = False,
        include_spot: bool = False,
    ) -> list[dict[str, Any]]:
        """Call ``GET /api/v1/instances/types``."""
        params: dict[str, Any] = {}
        if gpu_type:
            params["gpu_type"] = gpu_type
        if gpu_count is not None:
            params["gpu_count"] = gpu_count
        if region:
            params["region"] = region
        if include_community:
            params["include_community"] = "true"
        if include_spot:
            params["include_spot"] = "true"
        data = self.request("GET", "/instances/types", params=params or None)
        if not isinstance(data, list):
            raise RuncrateAPIError("Unexpected non-list response from GET /instances/types.")
        return [item for item in data if isinstance(item, dict)]

    def select_instance_type(
        self,
        *,
        gpu_type: str | None = None,
        gpu_count: int = 1,
        region: str | None = None,
        cpu_cores: int | None = None,
        memory: int | None = None,
        storage: int | None = None,
        include_community: bool = False,
        include_spot: bool = False,
        eea_only: bool = False,
        max_hourly_rate: float | None = None,
        allow_port_mapped: bool = True,
        instance_type_id: str | None = None,
    ) -> dict[str, Any]:
        """Select the lowest-cost matching on-demand offer from ``GET /api/v1/instances/types``."""
        offers = self.list_instance_types(
            gpu_type=gpu_type if instance_type_id is None else None,
            gpu_count=gpu_count if instance_type_id is None else None,
            region=region if instance_type_id is None else None,
            include_community=include_community,
            include_spot=include_spot,
        )

        if instance_type_id is not None:
            for offer in offers:
                if offer.get("id") == instance_type_id:
                    if offer.get("term_only") is True:
                        raise RuncrateAPIError(
                            f"Instance type {instance_type_id!r} is offered on prepaid terms only "
                            "(term_only=true) and cannot be launched as an hourly deployment."
                        )
                    rate = _numeric_rate(offer)
                    if max_hourly_rate is not None and rate is not None and rate > max_hourly_rate:
                        raise RuncrateAPIError(
                            f"Instance type {instance_type_id!r} hourly rate (${rate:.2f}/hr) "
                            f"exceeds max_hourly_rate (${max_hourly_rate:.2f}/hr)."
                        )
                    if eea_only and not _is_eea_offer(offer):
                        loc = offer.get("location")
                        raise RuncrateAPIError(
                            f"Instance type {instance_type_id!r} (location={loc!r}) "
                            "does not match eea_only=true."
                        )
                    if not allow_port_mapped and _is_port_mapped_offer(offer):
                        raise RuncrateAPIError(
                            f"Instance type {instance_type_id!r} is a container or port-mapped "
                            "host, which is not supported for this deployment configuration "
                            "(local model uploads, non-public links, or non-standard ports require "
                            f"a VM; port-mapped links support ports "
                            f"{_DEFAULT_CONTAINER_LINK_PORTS} with endpoint_access='public' only)."
                        )
                    return offer
            raise RuncrateAPIError(
                f"Instance type {instance_type_id!r} was not found in available Runcrate offers."
            )

        candidates: list[tuple[float, dict[str, Any]]] = []
        for offer in offers:
            if not offer.get("id"):
                continue
            if offer.get("term_only") is True:
                continue
            if not allow_port_mapped and _is_port_mapped_offer(offer):
                continue
            if eea_only and not _is_eea_offer(offer):
                continue
            if gpu_count is not None and offer.get("gpu_count") is not None:
                try:
                    if int(offer["gpu_count"]) != gpu_count:
                        continue
                except (TypeError, ValueError):
                    continue
            if cpu_cores is not None and _int_or_zero(offer.get("cpu_cores")) < cpu_cores:
                continue
            if memory is not None and _int_or_zero(offer.get("memory_gb")) < memory:
                continue
            if storage is not None and _int_or_zero(offer.get("storage_gb")) < storage:
                continue
            rate = _numeric_rate(offer)
            if rate is None:
                continue
            if max_hourly_rate is not None and rate > max_hourly_rate:
                continue
            candidates.append((rate, offer))

        if not candidates:
            criteria = [
                f"gpu_type={gpu_type}" if gpu_type else None,
                f"gpu_count={gpu_count}",
                f"region={region}" if region else None,
                f"max_hourly_rate=${max_hourly_rate:.2f}" if max_hourly_rate is not None else None,
                "direct_vm_only=true" if not allow_port_mapped else None,
                "eea_only=true" if eea_only else None,
            ]
            summary = ", ".join(c for c in criteria if c)
            raise RuncrateAPIError(
                f"No available Runcrate GPU offers matched criteria ({summary})."
            )

        candidates.sort(key=lambda item: (item[0], str(item[1].get("id", ""))))
        return candidates[0][1]

    # ------------------------------------------------------------------ links

    def list_instance_links(self, instance_id: str) -> list[dict[str, Any]]:
        """Call ``GET /api/v1/instances/{id}/links``."""
        seg = _encode_path_segment(instance_id, "instance_id")
        data = self.request("GET", f"/instances/{seg}/links")
        if not isinstance(data, list):
            raise RuncrateAPIError(f"Unexpected response from GET /instances/{instance_id}/links.")
        return [item for item in data if isinstance(item, dict)]

    def create_instance_link(
        self,
        instance_id: str,
        *,
        port: int,
        access: str = "public",
        sources: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /api/v1/instances/{id}/links``."""
        seg = _encode_path_segment(instance_id, "instance_id")
        body: dict[str, Any] = {"port": int(port), "access": access}
        if access == "ips":
            body["sources"] = list(sources or [])
        data = self.request(
            "POST",
            f"/instances/{seg}/links",
            body=body,
            retry_on_5xx=False,
        )
        if not isinstance(data, dict):
            raise RuncrateAPIError(f"Unexpected response from POST /instances/{instance_id}/links.")
        return data

    # ------------------------------------------------------------------ files

    def upload_file(self, instance_id: str, *, remote_path: str, content: str) -> dict[str, Any]:
        """Call ``POST /api/v1/instances/{id}/upload`` to write a file on a running VM."""
        seg = _encode_path_segment(instance_id, "instance_id")
        data = self.request(
            "POST",
            f"/instances/{seg}/upload",
            body={"path": remote_path, "content": content},
            timeout=self._launch_timeout,
            retry_on_5xx=False,
        )
        if not isinstance(data, dict):
            raise RuncrateAPIError(
                f"Unexpected response from POST /instances/{instance_id}/upload."
            )
        return data

    def exec_command(
        self,
        instance_id: str,
        command: str,
        *,
        timeout_ms: int = 15_000,
    ) -> ExecResult:
        """Call ``POST /api/v1/instances/{id}/exec`` to run a command on a running VM."""
        seg = _encode_path_segment(instance_id, "instance_id")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string.")
        if len(command) > 10_000:
            raise ValueError("command exceeds Runcrate's 10,000-character limit.")
        clamped_ms = max(1_000, min(int(timeout_ms), 60_000))
        http_timeout = max(self._timeout, (clamped_ms / 1000.0) + 10.0)
        data = self.request(
            "POST",
            f"/instances/{seg}/exec",
            body={"command": command, "timeout": clamped_ms},
            timeout=http_timeout,
            retry_on_5xx=False,
        )
        if not isinstance(data, dict):
            raise RuncrateAPIError(
                f"Unexpected response from POST /instances/{instance_id}/exec."
            )
        raw_code = data.get("exitCode")
        if isinstance(raw_code, bool) or not isinstance(raw_code, int):
            raise RuncrateAPIError(
                f"POST /instances/{instance_id}/exec response missing integer exitCode."
            )
        raw_output = data.get("output")
        output = raw_output if isinstance(raw_output, str) else ""
        return ExecResult(exit_code=raw_code, output=output)


def _numeric_rate(offer: dict[str, Any]) -> float | None:
    raw = offer.get("hourly_rate")
    if raw is None:
        raw = offer.get("cost_per_hour")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val >= 0 else None


def _int_or_zero(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
