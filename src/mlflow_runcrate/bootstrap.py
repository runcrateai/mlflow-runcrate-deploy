"""Model staging and Runcrate boot-script generation for MLflow serving."""

from __future__ import annotations

import base64
import gzip
import io
import math
import os
import shlex
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlparse

from mlflow_runcrate.config import RESERVED_INSTANCE_PORTS, DeploymentConfig

REMOTE_WORK_DIR = "/opt/mlflow-runcrate"
REMOTE_MODEL_DIR = f"{REMOTE_WORK_DIR}/model"
REMOTE_MODEL_DIR_FILE = f"{REMOTE_WORK_DIR}/model_dir.txt"
REMOTE_BUNDLE_B64_PATH = f"{REMOTE_WORK_DIR}/model.tar.gz.b64"
REMOTE_BUNDLE_READY_PATH = f"{REMOTE_WORK_DIR}/model.ready"
REMOTE_LOG_PATH = "/var/log/mlflow-runcrate.log"

# Keep single POST /api/v1/instances/{id}/upload JSON bodies safely below the 1 MB route cap.
MAX_UPLOAD_B64_BYTES = 750_000
# Runcrate caps custom launch script packedCost at 5,000 (src/lib/providers/launch-script-pack.ts).
RUNCRATE_CUSTOM_SCRIPT_COST_LIMIT = 5_000

_REMOTE_SCHEMES = frozenset(
    {
        "s3",
        "gs",
        "gcs",
        "wasbs",
        "abfss",
        "https",
        "http",
        "dbfs",
        "hf",
        "r2",
        "oci",
        "hdfs",
        "ftp",
        "sftp",
    }
)
_MLFLOW_STORE_SCHEMES = frozenset({"runs", "models"})
_LOCAL_TRACKING_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})


@dataclass(frozen=True)
class ModelSource:
    """Resolved model source strategy for a Runcrate deployment."""

    kind: Literal["remote", "volume", "local_upload"]
    uri: str
    bundle_b64: str | None = None
    bundle_bytes: int = 0


def is_local_tracking_uri(tracking_uri: str | None) -> bool:
    """Return True if ``tracking_uri`` cannot be reached from a remote Runcrate GPU."""
    if not tracking_uri:
        return True
    cleaned = tracking_uri.strip()
    if not cleaned:
        return True
    parsed = urlparse(cleaned)
    if not parsed.scheme or parsed.scheme in {"file", "sqlite"}:
        return True
    if parsed.scheme in {"http", "https"}:
        host = (parsed.hostname or "").lower()
        return host in _LOCAL_TRACKING_HOSTS
    return False


def _is_local_uri_path(model_uri: str) -> Path | None:
    parsed = urlparse(model_uri)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path)).expanduser()
    if not parsed.scheme:
        return Path(model_uri).expanduser()
    # Handle Windows-style drive letters gracefully without misclassifying schemes.
    if len(parsed.scheme) == 1 and os.path.exists(model_uri):
        return Path(model_uri)
    return None


def pack_model_directory(model_dir: Path) -> tuple[str, int]:
    """Package a local MLflow model directory into a base64-encoded ``.tar.gz`` archive.

    Validates that ``MLmodel`` exists, refuses symlinks escaping ``model_dir`` and special files,
    and enforces Runcrate's ``/upload`` size ceiling before launching any GPU instance.
    """
    resolved_root = model_dir.resolve(strict=True)
    if not resolved_root.is_dir():
        raise ValueError(f"Local model path is not a directory: {model_dir}")
    if not (resolved_root / "MLmodel").is_file():
        raise ValueError(
            f"Directory {model_dir} does not contain an 'MLmodel' file. "
            "Pass a valid MLflow model directory or remote model URI."
        )

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
            dirnames.sort()
            filenames.sort()
            current_dir = Path(dirpath)
            rel_dir = current_dir.relative_to(resolved_root)

            for name in list(dirnames):
                child = current_dir / name
                if child.is_symlink():
                    raise ValueError(
                        f"Refusing to package symlinked directory inside model directory: {child}"
                    )

            for filename in filenames:
                file_path = current_dir / filename
                if file_path.is_symlink():
                    try:
                        target = file_path.resolve(strict=True)
                    except OSError as exc:
                        raise ValueError(
                            f"Broken or unreadable symlink inside model directory: {file_path}"
                        ) from exc
                    if not target.is_relative_to(resolved_root):
                        raise ValueError(
                            f"Refusing to package symlink escaping model directory: {file_path}"
                        )
                    if not target.is_file():
                        raise ValueError(
                            f"Refusing to package non-regular symlink target: {file_path}"
                        )
                    arcname = str((rel_dir / filename).as_posix())
                    tar.add(str(target), arcname=arcname, recursive=False)
                elif file_path.is_file():
                    arcname = str((rel_dir / filename).as_posix())
                    tar.add(str(file_path), arcname=arcname, recursive=False)

    raw_bytes = buf.getvalue()
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    if len(encoded) > MAX_UPLOAD_B64_BYTES:
        kb = len(raw_bytes) / 1024
        raise ValueError(
            f"Compressed local model bundle is {kb:.0f} KB (exceeds direct /upload limit "
            "of ~550 KB compressed). Store larger models in remote artifact storage (s3://, gs://, "
            "a remote MLflow Tracking Server) or on a Runcrate storage volume (storage_id mounted "
            "at /workspace/...) instead."
        )
    return encoded, len(raw_bytes)


def prepare_model_source(
    model_uri: str,
    *,
    config: DeploymentConfig,
    tracking_uri: str | None = None,
) -> ModelSource:
    """Decide whether a model will be downloaded remotely, read from /workspace, or uploaded."""
    if not isinstance(model_uri, str) or not model_uri.strip():
        raise ValueError("model_uri must be a non-empty string.")
    cleaned_uri = model_uri.strip()
    if any(ch in cleaned_uri for ch in ("\x00", "\n", "\r")):
        raise ValueError("model_uri must not contain NUL or newline characters.")

    # Model already stored on an attached Runcrate storage volume (/workspace/...).
    if config.storage_id and (
        cleaned_uri == "/workspace" or cleaned_uri.startswith("/workspace/")
    ):
        return ModelSource(kind="volume", uri=cleaned_uri)

    parsed = urlparse(cleaned_uri)
    scheme = parsed.scheme.lower()

    if scheme in _MLFLOW_STORE_SCHEMES:
        effective_tracking = config.mlflow_tracking_uri or tracking_uri
        if not is_local_tracking_uri(effective_tracking):
            return ModelSource(kind="remote", uri=cleaned_uri)

        # Resolve local runs:/ or models:/ artifacts into a temp directory and clean it up.
        import mlflow.artifacts

        with tempfile.TemporaryDirectory(prefix="mlflow-runcrate-") as tmp_dir:
            local_downloaded = Path(
                mlflow.artifacts.download_artifacts(
                    artifact_uri=cleaned_uri,
                    dst_path=tmp_dir,
                    tracking_uri=effective_tracking,
                )
            )
            encoded, raw_len = pack_model_directory(local_downloaded)
        return ModelSource(
            kind="local_upload",
            uri=cleaned_uri,
            bundle_b64=encoded,
            bundle_bytes=raw_len,
        )

    local_path = _is_local_uri_path(cleaned_uri)
    if local_path is not None:
        if not local_path.exists():
            raise ValueError(
                f"Local model_uri {cleaned_uri!r} does not exist. If this path lives on a "
                "Runcrate storage volume, also pass config={'storage_id': '<volume-id>'} "
                "with a path under /workspace/."
            )
        encoded, raw_len = pack_model_directory(local_path)
        return ModelSource(
            kind="local_upload",
            uri=cleaned_uri,
            bundle_b64=encoded,
            bundle_bytes=raw_len,
        )

    if scheme in _REMOTE_SCHEMES:
        if scheme in {"http", "https"} and (parsed.hostname or "").lower() in _LOCAL_TRACKING_HOSTS:
            raise ValueError(
                f"model_uri {cleaned_uri!r} points to localhost and cannot be fetched from a "
                "remote Runcrate GPU instance."
            )
        return ModelSource(kind="remote", uri=cleaned_uri)

    # Allow other MLflow artifact URI schemes (e.g. mlflow-artifacts:, catalog URIs) remotely.
    return ModelSource(kind="remote", uri=cleaned_uri)


def choose_internal_port(public_port: int) -> int:
    """Pick a loopback upstream port for ``mlflow models serve`` behind the bearer proxy."""
    candidate = public_port + 10_000 if public_port <= 55_000 else public_port - 10_000
    while candidate == public_port or candidate in RESERVED_INSTANCE_PORTS or candidate < 1024:
        candidate = 1024 + ((candidate + 1) % 60_000)
    return candidate


def packed_script_cost(script: str) -> int:
    """Compute Runcrate's exact launch-script size budget metric (launch-script-pack.ts)."""
    compressed = gzip.compress(script.encode("utf-8"), compresslevel=9)
    return math.ceil((len(compressed) * 16) / 9)


def build_launch_env(
    config: DeploymentConfig,
    *,
    model_source: ModelSource,
    effective_tracking_uri: str | None = None,
) -> list[dict[str, str]]:
    """Build Runcrate encrypted ``env_vars`` list (never embedding secrets in launch scripts)."""
    env: dict[str, str] = config.env_dict()

    if model_source.kind in {"remote", "volume"}:
        env["MLFLOW_RUNCRATE_MODEL_URI"] = model_source.uri

    tracking = config.mlflow_tracking_uri or effective_tracking_uri
    if tracking and not is_local_tracking_uri(tracking) and "MLFLOW_TRACKING_URI" not in env:
        env["MLFLOW_TRACKING_URI"] = tracking

    if config.auth_token is not None:
        env["MLFLOW_RUNCRATE_AUTH_TOKEN"] = config.auth_token

    return [{"key": k, "value": v} for k, v in env.items()]


def render_launch_script(
    config: DeploymentConfig,
    *,
    model_source: ModelSource,
) -> str:
    """Render a compact, safely quoted bash bootstrap script for Runcrate GPU instances.

    Secrets (such as ``MLFLOW_RUNCRATE_AUTH_TOKEN`` or cloud credentials) are never embedded in
    this script; they are sourced at boot from ``/etc/runcrate/secrets.env``.
    """
    mlflow_pkg = f"mlflow=={config.mlflow_version}" if config.mlflow_version else "mlflow"
    pip_pkgs = [mlflow_pkg, *config.extra_pip_packages]
    quoted_pkgs = " ".join(shlex.quote(pkg) for pkg in pip_pkgs)

    use_proxy = config.auth_token is not None
    bind_host = "127.0.0.1" if use_proxy else "0.0.0.0"
    bind_port = choose_internal_port(config.port) if use_proxy else config.port
    upload_wait_secs = max(60, int(config.ready_timeout_seconds))

    lines: list[str] = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "set +x",
        f"(umask 077; touch {shlex.quote(REMOTE_LOG_PATH)})",
        f"chmod 600 {shlex.quote(REMOTE_LOG_PATH)}",
        f"exec >>{shlex.quote(REMOTE_LOG_PATH)} 2>&1",
        'export PATH="/root/.local/bin:$PATH"',
        (
            "if [ -f /etc/runcrate/secrets.env ]; then "
            "set -a; . /etc/runcrate/secrets.env; set +a; fi"
        ),
        f"mkdir -p {shlex.quote(REMOTE_WORK_DIR)} {shlex.quote(REMOTE_MODEL_DIR)}",
    ]

    if config.use_system_python:
        lines.extend(
            [
                "if [ -f /etc/systemd/system/runcrate-python.service ]; then",
                "  systemctl start runcrate-python.service || true",
                "fi",
                'PY="$(command -v python3)"',
            ]
        )
    else:
        venv_dir = f"{REMOTE_WORK_DIR}/venv"
        lines.extend(
            [
                f"VENV={shlex.quote(venv_dir)}",
                'if [ ! -x "$VENV/bin/python" ]; then',
                (
                    '  if command -v uv >/dev/null 2>&1; then uv venv "$VENV"; '
                    'else python3 -m venv "$VENV"; fi'
                ),
                "fi",
                'PY="$VENV/bin/python"',
            ]
        )

    lines.extend(
        [
            (
                'pip_install() { if command -v uv >/dev/null 2>&1; '
                'then uv pip install --python "$PY" -q "$@"; '
                'else "$PY" -m pip install -q "$@"; fi; }'
            ),
            f"pip_install {quoted_pkgs}",
        ]
    )

    if model_source.kind == "local_upload":
        ready_q = shlex.quote(REMOTE_BUNDLE_READY_PATH)
        b64_q = shlex.quote(REMOTE_BUNDLE_B64_PATH)
        lines.extend(
            [
                f"for _ in $(seq 1 {upload_wait_secs}); do",
                f"  [ -f {ready_q} ] && break",
                "  sleep 1",
                "done",
                f'[ -f {ready_q} ] || {{ echo "Timed out waiting for model bundle"; exit 1; }}',
                '"$PY" - <<\'PYEOF\'',
                "import base64, io, os, tarfile",
                f"dst = os.path.realpath({REMOTE_MODEL_DIR!r})",
                (
                    f"raw = base64.b64decode("
                    f"open({REMOTE_BUNDLE_B64_PATH!r}, 'r', encoding='ascii').read())"
                ),
                "with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tf:",
                "    for m in tf.getmembers():",
                "        if not (m.isfile() or m.isdir()):",
                "            raise RuntimeError(f'Unsafe tar member: {m.name}')",
                "        target = os.path.realpath(os.path.join(dst, m.name))",
                "        if target != dst and not target.startswith(dst + os.sep):",
                "            raise RuntimeError(f'Tar path escape: {m.name}')",
                "    kw = {'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}",
                "    tf.extractall(dst, **kw)",
                "PYEOF",
                f"rm -f {b64_q} {ready_q}",
                f"MODEL_DIR={shlex.quote(REMOTE_MODEL_DIR)}",
            ]
        )
    elif model_source.kind == "volume":
        lines.append('MODEL_DIR="$MLFLOW_RUNCRATE_MODEL_URI"')
    else:
        lines.extend(
            [
                '"$PY" - <<\'PYEOF\'',
                "import os, mlflow.artifacts",
                (
                    f"p = mlflow.artifacts.download_artifacts("
                    f"artifact_uri=os.environ['MLFLOW_RUNCRATE_MODEL_URI'], "
                    f"dst_path={REMOTE_MODEL_DIR!r})"
                ),
                f"open({REMOTE_MODEL_DIR_FILE!r}, 'w', encoding='utf-8').write(p)",
                "PYEOF",
                f'MODEL_DIR="$(cat {shlex.quote(REMOTE_MODEL_DIR_FILE)})"',
            ]
        )

    if config.install_model_deps:
        lines.append(
            'if [ -f "$MODEL_DIR/requirements.txt" ]; then '
            'pip_install -r "$MODEL_DIR/requirements.txt"; fi'
        )

    serve_cmd = (
        f'nohup "$PY" -m mlflow models serve -m "$MODEL_DIR" '
        f"--env-manager local --host {shlex.quote(bind_host)} "
        f"--port {bind_port} --workers {config.workers} "
        f"</dev/null >>{shlex.quote(REMOTE_LOG_PATH)} 2>&1 &"
    )
    lines.append(serve_cmd)

    if use_proxy:
        proxy_path = f"{REMOTE_WORK_DIR}/auth_proxy.py"
        lines.extend(
            [
                f"cat > {shlex.quote(proxy_path)} <<'PROXYEOF'",
                "import hmac, http.client, http.server, os",
                f"PUB={config.port}; UP={bind_port}; MAX_BODY=67108864",
                "TOK=os.environ.get('MLFLOW_RUNCRATE_AUTH_TOKEN','')",
                (
                    "SKIP={'host','connection','keep-alive','proxy-authenticate',"
                    "'proxy-authorization','te','trailers','transfer-encoding','upgrade'}"
                ),
                "class H(http.server.BaseHTTPRequestHandler):",
                "    protocol_version='HTTP/1.1'",
                "    timeout=60",
                "    def _send(self, code, body=b'', ctype=None):",
                "        self.close_connection=True",
                "        self.send_response(code)",
                "        if ctype: self.send_header('Content-Type', ctype)",
                "        self.send_header('Content-Length', str(len(body)))",
                "        self.send_header('Connection', 'close')",
                "        self.end_headers()",
                "        if body: self.wfile.write(body)",
                "    def _go(self, m):",
                "        self.close_connection=True",
                "        p=self.path.split('?',1)[0]",
                "        if not (m=='GET' and p in ('/ping','/health')):",
                "            a=self.headers.get('Authorization','')",
                (
                    "            ok=bool(TOK) and a.startswith('Bearer ') "
                    "and hmac.compare_digest(a[7:],TOK)"
                ),
                "            if not ok:",
                (
                    "                self._send("
                    "401,b'{\"error\":\"Unauthorized\"}','application/json')"
                ),
                "                return",
                "        if self.headers.get_all('Transfer-Encoding'):",
                "            self._send(411); return",
                "        cl=self.headers.get_all('Content-Length') or []",
                "        if len(cl)>1:",
                "            self._send(400); return",
                "        raw_cl=cl[0].strip() if cl else '0'",
                "        if not raw_cl.isascii() or not raw_cl.isdigit():",
                "            self._send(400); return",
                "        n=int(raw_cl)",
                "        if m=='GET' and n>0:",
                "            self._send(400); return",
                "        if n>MAX_BODY:",
                "            self._send(413); return",
                "        body=self.rfile.read(n) if n>0 else None",
                "        if n>0 and (body is None or len(body)!=n):",
                "            self._send(400); return",
                (
                    "        hdrs={k:v for k,v in self.headers.items() "
                    "if k.lower() not in SKIP "
                    "and k.lower() not in ('authorization','content-length','expect')}"
                ),
                "        c=http.client.HTTPConnection('127.0.0.1',UP,timeout=300)",
                "        try:",
                "            c.request(m,self.path,body=body,headers=hdrs)",
                "            r=c.getresponse(); d=r.read()",
                "            self.send_response(r.status)",
                "            for k,v in r.getheaders():",
                "                if k.lower() not in SKIP and k.lower()!='content-length':",
                "                    self.send_header(k,v)",
                "            self.send_header('Content-Length',str(len(d)))",
                "            self.send_header('Connection','close')",
                "            self.end_headers(); self.wfile.write(d)",
                "        except Exception:",
                "            self._send(502)",
                "        finally:",
                "            c.close()",
                "    def do_GET(self): self._go('GET')",
                "    def do_POST(self): self._go('POST')",
                "    def log_message(self,*a): pass",
                "http.server.ThreadingHTTPServer(('0.0.0.0',PUB),H).serve_forever()",
                "PROXYEOF",
                (
                    f'nohup "$PY" {shlex.quote(proxy_path)} '
                    f"</dev/null >>{shlex.quote(REMOTE_LOG_PATH)} 2>&1 &"
                ),
            ]
        )

    script = "\n".join(lines) + "\n"
    cost = packed_script_cost(script)
    if cost > RUNCRATE_CUSTOM_SCRIPT_COST_LIMIT:
        raise ValueError(
            f"Generated launch script exceeds Runcrate's launch script budget "
            f"(packed cost {cost} > {RUNCRATE_CUSTOM_SCRIPT_COST_LIMIT}). "
            "Reduce extra_pip_packages or bake dependencies into a storage volume."
        )
    return script


def encode_launch_script(script: str) -> str:
    """Base64-encode a launch script for ``POST /api/v1/instances`` ``launch_script_base64``."""
    return base64.b64encode(script.encode("utf-8")).decode("ascii")
