# mlflow-runcrate-deploy

MLflow deployment plugin for [Runcrate](https://www.runcrate.ai), an AI cloud for on-demand NVIDIA and AMD GPU instances.

`mlflow-runcrate-deploy` implements MLflow's standard `mlflow.deployments` `BaseDeploymentClient` interface so you can deploy, update, query, list, and tear down GPU-backed MLflow model endpoints directly from Python (`get_deploy_client("runcrate")`) or the MLflow CLI (`mlflow deployments create -t runcrate ...`).

## Features

- **Native MLflow plugin integration:** Registers the `runcrate` entry point under `mlflow.deployments`, supporting both Python (`mlflow.deployments.get_deploy_client("runcrate")`) and the `mlflow deployments` CLI (`create`, `update`, `list`, `get`, `predict`, `delete`, `run-local`, and `help`).
- **Managed HTTPS endpoints:** Provisions a Runcrate GPU instance, boots `mlflow models serve`, and attaches a Runcrate HTTPS link (`https://<port>-<instance>.runcrate.app`) with `/ping` readiness verification.
- **Flexible model sourcing:** Supports remote artifact URIs (`s3://`, `gs://`, `https://`, or `runs:/` / `models:/` backed by a remote MLflow Tracking Server), persistent Runcrate storage volumes (`storage_id` mounted at `/workspace/...`), and direct upload of compact local MLflow model directories (up to ~550 KB compressed).
- **Safe blue/green replacement updates:** `update_deployment` provisions and health-checks the replacement instance before terminating the previous generation, leaving the live deployment intact if the new build fails. Each update allocates a new instance HTTPS URL, so `client.predict()` resolves the active generation automatically while direct HTTP callers holding a saved `endpoint_url` must refresh it from `get_deployment()` or the `update_deployment()` return value.
- **Security and cost guardrails:** Delivers environment variables and optional `/invocations` Bearer auth tokens strictly through Runcrate's encrypted launch environment (`env_vars`), supports IP-allowlisted HTTPS links (`endpoint_access="ips"`), enforces `max_hourly_rate` / `expected_hourly_rate` guardrails, and cleans up failed boots automatically.

## Installation

```bash
pip install mlflow-runcrate-deploy
```

If you also use `pandas.DataFrame` inputs or the `mlflow deployments predict` CLI, install `mlflow` and `pandas`:

```bash
pip install mlflow mlflow-runcrate-deploy pandas
```

## Authentication

Create an API key in the [Runcrate dashboard](https://www.runcrate.ai/dashboard/api-keys), then configure it via environment variable or key file:

```bash
# Option 1: environment variable
export RUNCRATE_API_KEY="rc_live_..."

# Option 2: key file
mkdir -p ~/.runcrate
chmod 700 ~/.runcrate
printf '%s\n' 'rc_live_...' > ~/.runcrate/api_key
chmod 600 ~/.runcrate/api_key
```

Optional environment variables:

- `RUNCRATE_API_URL`: Override the Runcrate API base URL (defaults to `https://www.runcrate.ai/api/v1`).
- `MLFLOW_RUNCRATE_AUTH_TOKEN`: Optional Bearer token used to protect `/invocations` on newly deployed endpoints and automatically attached by `client.predict(...)`.

## Quickstart

### Python API

```python
import pandas as pd
from mlflow.deployments import get_deploy_client

# Target any available region, or pin a default region with "runcrate:/us-east"
client = get_deploy_client("runcrate")

# Deploy a model from remote storage or a local MLflow model directory
deployment = client.create_deployment(
    name="fraud-classifier",
    model_uri="s3://my-bucket/mlflow/fraud-classifier",
    config={
        "gpu_type": "L40S",
        "gpu_count": 1,
        "extra_pip_packages": ["boto3", "scikit-learn"],
        "idle_shutdown_minutes": 30,
    },
)

print("Endpoint URL:", deployment["endpoint_url"])

# Run predictions
df = pd.DataFrame({"amount": [42.5, 910.0], "score": [0.12, 0.89]})
response = client.predict("fraud-classifier", df)
print("Predictions:", response.get_predictions())

# List and inspect active deployments
print(client.list_deployments())
print(client.get_deployment("fraud-classifier"))

# Blue/green replacement update to a new model version (returns the new endpoint_url)
updated = client.update_deployment(
    name="fraud-classifier",
    model_uri="s3://my-bucket/mlflow/fraud-classifier-v2",
)
print("Updated Endpoint URL:", updated["endpoint_url"])

# Tear down the GPU instance
client.delete_deployment("fraud-classifier")
```

### MLflow CLI

```bash
# View target help and options
mlflow deployments help -t runcrate

# Test locally before launching a GPU
mlflow deployments run-local -t runcrate --name fraud-classifier -m ./my_model

# Deploy to Runcrate
mlflow deployments create \
  -t runcrate:/us-east \
  --name fraud-classifier \
  -m s3://my-bucket/mlflow/fraud-classifier \
  -C gpu_type=L40S \
  -C gpu_count=1 \
  -C extra_pip_packages=boto3,scikit-learn

# List, inspect, predict, update, and delete
mlflow deployments list -t runcrate
mlflow deployments get -t runcrate --name fraud-classifier
mlflow deployments predict -t runcrate --name fraud-classifier -I input.json
mlflow deployments update -t runcrate --name fraud-classifier -m s3://my-bucket/mlflow/fraud-classifier-v2
mlflow deployments delete -t runcrate --name fraud-classifier
```

## Securing Inference Endpoints

By default, Runcrate HTTPS links for programmatic model serving use `endpoint_access="public"`. For production endpoints, combine one or both of these protections:

1. **Bearer token authentication (`auth_token`):** Pass `config={"auth_token": "..."}` or set `MLFLOW_RUNCRATE_AUTH_TOKEN`. `mlflow models serve` binds exclusively to `127.0.0.1` inside the instance while a lightweight local proxy enforces constant-time Bearer token authentication on `/invocations` (keeping `GET /ping` and `GET /health` available for health probes). The token is delivered exclusively via Runcrate's encrypted launch environment (`env_vars`), never embedded in the boot script. Tokens passed only via `config={"auth_token": ...}` are kept in memory per client instance (not stored in Runcrate metadata), so when calling `update_deployment` from a new process or CLI invocation, set `MLFLOW_RUNCRATE_AUTH_TOKEN` or re-pass `config={"auth_token": ...}`; the plugin refuses to replace an authenticated deployment without a token unless you explicitly opt out with `config={"auth_token": None}` (or `-C auth_token=`).
2. **IP-allowlisted HTTPS links (`endpoint_access="ips"`):** Restrict traffic at Runcrate's HTTPS proxy to specific CIDR blocks (for example `config={"endpoint_access": "ips", "endpoint_sources": ["203.0.113.10/32"]}`). IP-restricted and workspace-gated links automatically select a firewall-managed VM.

## Configuration Reference

Live GPU availability and current rates can be queried via `GET /api/v1/instances/types` or viewed at [runcrate.ai/pricing](https://www.runcrate.ai/pricing).

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `gpu_type` | `str` | `"H100"` | Target GPU model (for example `H100`, `H200`, `B200`, `L40S`, `A100_80G`, `MI300X`). Ignored if `instance_type_id` is set. |
| `instance_type_id` | `str` | `None` | Exact offer ID from `GET /api/v1/instances/types`. |
| `gpu_count` | `int` | `1` | GPUs per instance (`1`, `2`, `4`, or `8`). |
| `region` | `str` | `None` | Runcrate region override (for example `us-east`, `eu-central`). Overrides the suffix in `runcrate:/<region>`. |
| `cpu_cores`, `memory`, `storage` | `int` | `None` | Minimum CPU cores, RAM (GB), and disk (GB). |
| `template` | `str` | `None` | Optional Runcrate OS or ML template ID. |
| `storage_id` | `str` | `None` | Runcrate storage volume ID mounted at `/workspace`. Allows serving large models directly from `/workspace/...`. |
| `ssh_key_id` | `str` | `None` | Optional Runcrate SSH key ID to attach for diagnostics. |
| `include_community` | `bool` | `False` | Allow community hosts in addition to datacenter GPUs. |
| `include_spot` | `bool` | `False` | Allow reclaimable spot instances. |
| `eea_only` | `bool` | `False` | Restrict launches to hosts registered in the European Economic Area. |
| `max_hourly_rate` | `float` | `None` | Client-side USD/hr ceiling enforced against `/api/v1/instances/types` before launch. |
| `expected_hourly_rate` | `float` | `None` | Server-side USD/hr price-change guard (rejects with HTTP 409 if the live rate rises more than 2%). |
| `max_runtime_minutes` | `int` | `None` | Hard runtime limit before automatic shutdown (`5` to `10080` minutes). |
| `idle_shutdown_minutes` | `int` | `None` | Idle GPU auto-shutdown threshold (`5` to `1440` minutes). |
| `auto_stop_action` | `str` | `"terminate"` | Action when runtime or idle limit fires (`"terminate"` or `"pause"`; `"pause"` requires `storage_id`). |
| `port` | `int` | `5000` | Serving port exposed via Runcrate HTTPS links. Port `5000` is supported on both VMs and port-mapped hosts. |
| `workers` | `int` | `1` | Worker count passed to `mlflow models serve` (`1` to `32`). |
| `endpoint_access` | `str` | `"public"` | Runcrate HTTPS link access mode: `"public"`, `"ips"`, or `"workspace"`. |
| `endpoint_sources` | `list[str]` | `[]` | Allowed IPv4/IPv6 CIDRs when `endpoint_access="ips"`. |
| `auth_token` | `str` | `None` | Optional Bearer token for `/invocations` (defaults to `MLFLOW_RUNCRATE_AUTH_TOKEN`). |
| `mlflow_tracking_uri` | `str` | `None` | Remote MLflow Tracking Server URI forwarded to the GPU instance for `runs:/` or `models:/` URIs. |
| `mlflow_version` | `str` | `None` | Pin a specific `mlflow` version on the GPU instance (for example `"2.22.0"`). |
| `extra_pip_packages` | `list[str]` | `[]` | Extra PEP 508 pip packages to install on boot (comma-separated string, or JSON array in CLI when a version specifier contains commas such as `["scikit-learn>=1.4,<2.0"]`). |
| `install_model_deps` | `bool` | `True` | Install the model's `requirements.txt` on boot when present. |
| `use_system_python` | `bool` | `False` | Use system `python3` instead of an isolated venv (useful with prebuilt ML templates). |
| `env_vars` | `dict` | `{}` | Extra encrypted environment variables (`RUNCRATE_*` and `MLFLOW_RUNCRATE_*` prefixes are reserved). |
| `wait_ready` | `bool` | `True` | Wait for instance boot and `/ping` readiness before returning (probed over HTTPS for `public` links, and over instance loopback via `/exec` for `ips` and `workspace` links). |
| `ready_timeout_seconds` | `float` | `600.0` | Maximum seconds to wait for instance boot and server readiness. |
| `poll_interval_seconds` | `float` | `5.0` | Seconds between readiness polls. |
| `predict_timeout_seconds` | `float` | `120.0` | HTTP request timeout for `predict()` calls. |
| `cleanup_on_failure` | `bool` | `True` | Terminate a newly launched instance if boot, upload, or readiness fails. |
| `allow_port_mapped` | `bool` | `True` | Allow port-mapped or container offers when compatible (automatically disabled for local uploads, non-public links, or custom ports). |

## Notes on Model URIs and Billing Windows

- **Local models vs. remote storage:** Local directories and local `runs:/` or `models:/` stores are compressed into a `.tar.gz` archive and uploaded to a Runcrate VM via `POST /api/v1/instances/{id}/upload` (up to ~550 KB compressed). For larger models (including LLMs and diffusion checkpoints), store artifacts in remote object storage (`s3://`, `gs://`), a remote MLflow Tracking Server, or a Runcrate storage volume (`storage_id`) mounted at `/workspace/...`.
- **Minimum billing windows (`HTTP 202 PAID_WINDOW`):** Some GPU offers include a minimum billing window (`minimum_billed_minutes`). If `delete_deployment` or `update_deployment` deletes an instance within its paid window, Runcrate responds with HTTP `202` and schedules automatic termination at `paid_until`. The plugin logs a warning with the scheduled stop time rather than raising an error.

## Development

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
uv run pytest
uv run ruff check src tests
uv run mypy src
```

## License

MIT License. Copyright (c) 2026 Aeonmind, LLC.
