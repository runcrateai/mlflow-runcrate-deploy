"""Tests for model staging, tar-slip safety, and launch-script generation."""

from __future__ import annotations

import base64
import io
import tarfile
from pathlib import Path

import pytest

from mlflow_runcrate.bootstrap import (
    RUNCRATE_CUSTOM_SCRIPT_COST_LIMIT,
    build_launch_env,
    encode_launch_script,
    pack_model_directory,
    packed_script_cost,
    prepare_model_source,
    render_launch_script,
)
from mlflow_runcrate.config import parse_deployment_config


def test_pack_model_directory_round_trip(sample_model_dir: Path) -> None:
    encoded, raw_len = pack_model_directory(sample_model_dir)
    assert raw_len > 0
    raw = base64.b64decode(encoded)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        names = sorted(tf.getnames())
    assert names == ["MLmodel", "model.pkl", "requirements.txt"]


def test_pack_model_directory_requires_mlmodel(tmp_path: Path) -> None:
    empty = tmp_path / "not_a_model"
    empty.mkdir()
    (empty / "weights.bin").write_bytes(b"abc")
    with pytest.raises(ValueError, match="MLmodel"):
        pack_model_directory(empty)


def test_pack_model_directory_blocks_escaping_symlink(
    sample_model_dir: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")
    (sample_model_dir / "leak.txt").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink escaping"):
        pack_model_directory(sample_model_dir)


def test_prepare_model_source_modes(sample_model_dir: Path) -> None:
    cfg = parse_deployment_config()

    local = prepare_model_source(str(sample_model_dir), config=cfg)
    assert local.kind == "local_upload"
    assert local.bundle_b64 is not None

    file_uri = prepare_model_source(sample_model_dir.as_uri(), config=cfg)
    assert file_uri.kind == "local_upload"

    s3 = prepare_model_source("s3://bucket/mlflow/model", config=cfg)
    assert s3.kind == "remote"
    assert s3.bundle_b64 is None

    remote_runs = prepare_model_source(
        "runs:/abc123/model",
        config=parse_deployment_config({"mlflow_tracking_uri": "https://mlflow.example.com"}),
    )
    assert remote_runs.kind == "remote"

    vol_cfg = parse_deployment_config({"storage_id": "vol-1"})
    vol = prepare_model_source("/workspace/models/llama", config=vol_cfg)
    assert vol.kind == "volume"
    assert vol.uri == "/workspace/models/llama"

    with pytest.raises(ValueError, match="localhost"):
        prepare_model_source("http://127.0.0.1:5000/model", config=cfg)


def test_launch_script_stays_within_runcrate_budget_and_never_embeds_secrets(
    sample_model_dir: Path,
) -> None:
    secret_token = "super-secret-bearer-token-987654321"
    cfg = parse_deployment_config(
        {
            "port": 5000,
            "workers": 2,
            "auth_token": secret_token,
            "mlflow_version": "2.22.0",
            "extra_pip_packages": ["boto3", "scikit-learn>=1.4"],
            "env_vars": {"HF_TOKEN": "hf_secret_value"},
        }
    )

    for source in (
        prepare_model_source(str(sample_model_dir), config=cfg),
        prepare_model_source("s3://bucket/model", config=cfg),
    ):
        script = render_launch_script(cfg, model_source=source)
        assert secret_token not in script
        assert "hf_secret_value" not in script
        assert "MLFLOW_RUNCRATE_AUTH_TOKEN" in script
        # auth_proxy.py marker is written early on boot for cross-process auth detection.
        assert script.index("cat > /opt/mlflow-runcrate/auth_proxy.py") < script.index(
            "pip_install "
        )
        assert packed_script_cost(script) < RUNCRATE_CUSTOM_SCRIPT_COST_LIMIT
        assert base64.b64decode(encode_launch_script(script)).decode("utf-8") == script

        # Verify embedded Python auth proxy compiles cleanly.
        marker_start = script.index("<<'PROXYEOF'\n") + len("<<'PROXYEOF'\n")
        marker_end = script.index("\nPROXYEOF")
        proxy_src = script[marker_start:marker_end]
        compile(proxy_src, "auth_proxy.py", "exec")

    env_vars = build_launch_env(
        cfg,
        model_source=prepare_model_source("s3://bucket/model", config=cfg),
        effective_tracking_uri="https://mlflow.example.com",
    )
    env_map = {item["key"]: item["value"] for item in env_vars}
    assert env_map["MLFLOW_RUNCRATE_AUTH_TOKEN"] == secret_token
    assert env_map["MLFLOW_RUNCRATE_MODEL_URI"] == "s3://bucket/model"
    assert env_map["MLFLOW_TRACKING_URI"] == "https://mlflow.example.com"
    assert env_map["HF_TOKEN"] == "hf_secret_value"


def test_remote_script_captures_download_return_path_and_omits_proxy_when_no_token() -> None:
    cfg = parse_deployment_config({"port": 8000})
    source = prepare_model_source("s3://bucket/model", config=cfg)
    script = render_launch_script(cfg, model_source=source)
    # Must persist returned path from download_artifacts() to file, avoiding nested subdir bugs.
    assert "model_dir.txt" in script
    assert 'MODEL_DIR="$(cat /opt/mlflow-runcrate/model_dir.txt)"' in script
    # Must not use process substitution tee pipe that can hang background daemons.
    assert ">(tee" not in script
    assert "</dev/null" in script
    assert "auth_proxy.py" not in script
    assert "--host 0.0.0.0 --port 8000" in script
    assert packed_script_cost(script) < RUNCRATE_CUSTOM_SCRIPT_COST_LIMIT


def test_pack_model_directory_rejects_symlinked_directory_and_broken_symlink(
    sample_model_dir: Path, tmp_path: Path
) -> None:
    sub = tmp_path / "other_dir"
    sub.mkdir()
    (sub / "data.bin").write_bytes(b"123")
    linked_dir = sample_model_dir / "linked_dir"
    linked_dir.symlink_to(sub)
    with pytest.raises(ValueError, match="symlinked directory"):
        pack_model_directory(sample_model_dir)
    linked_dir.unlink()

    broken = sample_model_dir / "dangling.pkl"
    broken.symlink_to(sample_model_dir / "does_not_exist.pkl")
    with pytest.raises(ValueError, match="Broken or unreadable symlink"):
        pack_model_directory(sample_model_dir)


def test_generated_auth_proxy_enforces_bearer_auth_over_loopback(tmp_path: Path) -> None:
    import http.client
    import http.server
    import json
    import os
    import socket
    import subprocess
    import sys
    import threading
    import time

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    upstream_port = _free_port()
    proxy_port = _free_port()
    seen_upstream_auth: list[str | None] = []

    class Upstream(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/ping":
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            seen_upstream_auth.append(self.headers.get("Authorization"))
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n)
            out = json.dumps({"predictions": [len(raw)]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", upstream_port), Upstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    cfg = parse_deployment_config({"port": 5000, "auth_token": "tok_live_test"})
    script = render_launch_script(cfg, model_source=prepare_model_source("s3://b/m", config=cfg))
    start = script.index("<<'PROXYEOF'\n") + len("<<'PROXYEOF'\n")
    end = script.index("\nPROXYEOF")
    proxy_src = script[start:end].replace(
        "PUB=5000; UP=15000;", f"PUB={proxy_port}; UP={upstream_port};"
    )
    proxy_file = tmp_path / "auth_proxy.py"
    proxy_file.write_text(proxy_src, encoding="utf-8")

    env = os.environ.copy()
    env["MLFLOW_RUNCRATE_AUTH_TOKEN"] = "tok_live_test"
    proc = subprocess.Popen([sys.executable, str(proxy_file)], env=env)
    try:
        # Wait briefly for proxy socket to accept connections.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=1.0)
                conn.request("GET", "/ping")
                r = conn.getresponse()
                body = r.read()
                conn.close()
                if r.status == 200 and body == b"ok":
                    break
            except OSError:
                time.sleep(0.05)
        else:
            pytest.fail("auth_proxy.py did not become ready on /ping")

        # Missing auth -> 401 + Connection: close
        conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=2.0)
        conn.request(
            "POST",
            "/invocations",
            body=b'{"instances":[1]}',
            headers={"Content-Type": "application/json"},
        )
        r_unauth = conn.getresponse()
        r_unauth.read()
        assert r_unauth.status == 401
        assert r_unauth.getheader("Connection", "").lower() == "close"
        conn.close()

        # Chunked transfer encoding -> 411
        conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=2.0)
        conn.request(
            "POST",
            "/invocations",
            headers={"Authorization": "Bearer tok_live_test", "Transfer-Encoding": "chunked"},
        )
        r_chunk = conn.getresponse()
        r_chunk.read()
        assert r_chunk.status == 411
        conn.close()

        # Multi-header Transfer-Encoding (gzip + chunked) -> 411
        with socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0) as raw_sock:
            raw_sock.sendall(
                b"POST /invocations HTTP/1.1\r\n"
                b"Host: localhost\r\n"
                b"Authorization: Bearer tok_live_test\r\n"
                b"Transfer-Encoding: gzip\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
            )
            raw_resp = raw_sock.recv(4096)
        assert raw_resp.startswith(b"HTTP/1.1 411 ")

        # Duplicate Content-Length -> 400
        with socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0) as raw_sock:
            raw_sock.sendall(
                b"POST /invocations HTTP/1.1\r\n"
                b"Host: localhost\r\n"
                b"Authorization: Bearer tok_live_test\r\n"
                b"Content-Length: 5\r\n"
                b"Content-Length: 10\r\n\r\nhello"
            )
            raw_resp = raw_sock.recv(4096)
        assert raw_resp.startswith(b"HTTP/1.1 400 ")

        # Non-RFC Content-Length ("1_0") -> 400
        with socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0) as raw_sock:
            raw_sock.sendall(
                b"POST /invocations HTTP/1.1\r\n"
                b"Host: localhost\r\n"
                b"Authorization: Bearer tok_live_test\r\n"
                b"Content-Length: 1_0\r\n\r\n0123456789"
            )
            raw_resp = raw_sock.recv(4096)
        assert raw_resp.startswith(b"HTTP/1.1 400 ")

        # Unauthenticated GET /ping with non-zero Content-Length -> 400 (no body allocation)
        with socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0) as raw_sock:
            raw_sock.sendall(
                b"GET /ping HTTP/1.1\r\n"
                b"Host: localhost\r\n"
                b"Content-Length: 67108864\r\n\r\n"
            )
            raw_resp = raw_sock.recv(4096)
        assert raw_resp.startswith(b"HTTP/1.1 400 ")

        # Unauthenticated GET /invocations -> 401 (contract used by cross-process auth detection)
        conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=2.0)
        conn.request("GET", "/invocations")
        r_get_inv = conn.getresponse()
        r_get_inv.read()
        conn.close()
        assert r_get_inv.status == 401

        # Valid bearer token -> 200 and Authorization stripped before upstream
        conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=2.0)
        conn.request(
            "POST",
            "/invocations",
            body=b'{"instances":[1,2]}',
            headers={"Authorization": "Bearer tok_live_test", "Content-Type": "application/json"},
        )
        r_ok = conn.getresponse()
        data = json.loads(r_ok.read().decode("utf-8"))
        conn.close()
        assert r_ok.status == 200
        assert data == {"predictions": [19]}
        assert seen_upstream_auth == [None]
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        server.shutdown()
        server.server_close()
