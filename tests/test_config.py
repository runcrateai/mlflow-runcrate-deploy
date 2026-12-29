"""Tests for Runcrate MLflow deployment configuration parsing and validation."""

from __future__ import annotations

import pytest

from mlflow_runcrate.config import (
    DEFAULT_GPU_TYPE,
    DEFAULT_SERVING_PORT,
    parse_deployment_config,
)


def test_defaults() -> None:
    cfg = parse_deployment_config()
    assert cfg.gpu_type == DEFAULT_GPU_TYPE
    assert cfg.gpu_count == 1
    assert cfg.port == DEFAULT_SERVING_PORT
    assert cfg.endpoint_access == "public"
    assert cfg.wait_ready is True
    assert cfg.cleanup_on_failure is True
    assert cfg.requires_direct_vm() is False


def test_cli_string_coercion() -> None:
    cfg = parse_deployment_config(
        {
            "gpu_type": "L40S",
            "gpu_count": "2",
            "region": "us-east",
            "cpu_cores": "8",
            "memory": "64",
            "storage": "200",
            "include_community": "true",
            "include_spot": "false",
            "eea_only": "1",
            "max_hourly_rate": "3.25",
            "expected_hourly_rate": "2.95",
            "max_runtime_minutes": "180",
            "idle_shutdown_minutes": "30",
            "port": "8000",
            "workers": "4",
            "endpoint_access": "ips",
            "endpoint_sources": "203.0.113.10/32, 198.51.100.0/24",
            "mlflow_version": "2.22.0",
            "extra_pip_packages": "boto3,scikit-learn>=1.4",
            "install_model_deps": "no",
            "use_system_python": "yes",
            "env_vars": '{"HF_TOKEN": "hf_abc", "LOG_LEVEL": "INFO"}',
            "wait_ready": "false",
            "ready_timeout_seconds": "900",
            "poll_interval_seconds": "2.5",
            "predict_timeout_seconds": "45",
            "cleanup_on_failure": "0",
            "allow_port_mapped": "false",
        }
    )
    assert cfg.gpu_type == "L40S"
    assert cfg.gpu_count == 2
    assert cfg.region == "us-east"
    assert cfg.include_community is True
    assert cfg.include_spot is False
    assert cfg.eea_only is True
    assert cfg.max_hourly_rate == pytest.approx(3.25)
    assert cfg.expected_hourly_rate == pytest.approx(2.95)
    assert cfg.port == 8000
    assert cfg.workers == 4
    assert cfg.endpoint_access == "ips"
    assert cfg.endpoint_sources == ("203.0.113.10/32", "198.51.100.0/24")
    assert cfg.extra_pip_packages == ("boto3", "scikit-learn>=1.4")
    assert cfg.install_model_deps is False
    assert cfg.use_system_python is True
    assert cfg.env_dict() == {"HF_TOKEN": "hf_abc", "LOG_LEVEL": "INFO"}
    assert cfg.wait_ready is False
    assert cfg.cleanup_on_failure is False
    assert cfg.requires_direct_vm() is True


def test_instance_type_id_clears_default_gpu_type() -> None:
    cfg = parse_deployment_config({"instance_type_id": "h100-1x-us-east"})
    assert cfg.instance_type_id == "h100-1x-us-east"
    assert cfg.gpu_type is None


def test_rejects_unknown_config_key() -> None:
    with pytest.raises(ValueError, match="Unknown Runcrate deployment config key"):
        parse_deployment_config({"gpu_tpye": "H100"})


@pytest.mark.parametrize("bad_count", [0, 3, 5, 6, 7, 9, True, "three"])
def test_rejects_invalid_gpu_count(bad_count: object) -> None:
    with pytest.raises(ValueError):
        parse_deployment_config({"gpu_count": bad_count})


@pytest.mark.parametrize("reserved_port", [22, 7681, 10010, 10011, 25443])
def test_rejects_reserved_runcrate_ports(reserved_port: int) -> None:
    with pytest.raises(ValueError, match="reserved"):
        parse_deployment_config({"port": reserved_port})


def test_requires_direct_vm_for_custom_port_or_local_upload() -> None:
    cfg_custom_port = parse_deployment_config({"port": 8099})
    assert cfg_custom_port.requires_direct_vm() is True

    cfg_std_port = parse_deployment_config({"port": 5000})
    assert cfg_std_port.requires_direct_vm(uploading_local_model=False) is False
    assert cfg_std_port.requires_direct_vm(uploading_local_model=True) is True


def test_pause_requires_storage_id() -> None:
    with pytest.raises(ValueError, match="storage_id"):
        parse_deployment_config({"auto_stop_action": "pause"})
    cfg = parse_deployment_config({"auto_stop_action": "pause", "storage_id": "vol-123"})
    assert cfg.auto_stop_action == "pause"


def test_endpoint_access_ips_validation() -> None:
    with pytest.raises(ValueError, match="endpoint_sources"):
        parse_deployment_config({"endpoint_access": "ips"})
    with pytest.raises(ValueError, match="wildcard CIDR"):
        parse_deployment_config({"endpoint_access": "ips", "endpoint_sources": ["0.0.0.0/0"]})
    with pytest.raises(ValueError, match="only be set"):
        parse_deployment_config(
            {"endpoint_access": "public", "endpoint_sources": ["203.0.113.10/32"]}
        )
    # Non-strict host-bits CIDR must be rejected rather than silently widened.
    with pytest.raises(ValueError, match="strict IP address or CIDR"):
        parse_deployment_config({"endpoint_access": "ips", "endpoint_sources": ["203.0.113.10/24"]})


def test_region_allows_runcrate_codes_and_display_names() -> None:
    assert parse_deployment_config({"region": "de/fra/2"}).region == "de/fra/2"
    assert parse_deployment_config({"region": "Montreal, Canada"}).region == "Montreal, Canada"
    assert parse_deployment_config({"region": "Logroño, Spain"}).region == "Logroño, Spain"
    with pytest.raises(ValueError, match="disallowed"):
        parse_deployment_config({"region": "us-east\n"})


def test_runtime_and_idle_limit_bounds() -> None:
    with pytest.raises(ValueError, match=">= 5"):
        parse_deployment_config({"max_runtime_minutes": 4})
    with pytest.raises(ValueError, match="<= 10080"):
        parse_deployment_config({"max_runtime_minutes": 10_081})
    with pytest.raises(ValueError, match=">= 5"):
        parse_deployment_config({"idle_shutdown_minutes": 1})
    with pytest.raises(ValueError, match="<= 1440"):
        parse_deployment_config({"idle_shutdown_minutes": 1_441})


def test_env_vars_rejects_trailing_newline_and_oversized_total() -> None:
    with pytest.raises(ValueError, match="invalid variable name"):
        parse_deployment_config({"env_vars": {"GOOD_KEY\n": "x"}})
    with pytest.raises(ValueError, match="combined names and values"):
        parse_deployment_config(
            {"env_vars": {"BIG_1": "a" * 31_000, "BIG_2": "b" * 31_000}}
        )


def test_extra_pip_packages_json_array_preserves_comma_specifiers() -> None:
    cfg = parse_deployment_config(
        {"extra_pip_packages": '["scikit-learn>=1.4,<2.0", "boto3"]'}
    )
    assert cfg.extra_pip_packages == ("scikit-learn>=1.4,<2.0", "boto3")


def test_rejects_reserved_and_malformed_env_vars() -> None:
    with pytest.raises(ValueError, match="RUNCRATE_"):
        parse_deployment_config({"env_vars": {"RUNCRATE_SECRET": "x"}})
    with pytest.raises(ValueError, match="MLFLOW_RUNCRATE_"):
        parse_deployment_config({"env_vars": {"MLFLOW_RUNCRATE_AUTH_TOKEN": "x"}})
    with pytest.raises(ValueError, match="invalid variable name"):
        parse_deployment_config({"env_vars": {"1BAD": "x"}})
    with pytest.raises(ValueError, match="NUL"):
        parse_deployment_config({"env_vars": {"GOOD": "a\x00b"}})


def test_rejects_pip_flag_injection() -> None:
    with pytest.raises(ValueError, match="extra_pip_packages"):
        parse_deployment_config({"extra_pip_packages": ["--extra-index-url", "https://evil.test"]})
    with pytest.raises(ValueError, match="extra_pip_packages"):
        parse_deployment_config({"extra_pip_packages": ["numpy; rm -rf /"]})
    with pytest.raises(ValueError, match="mlflow_version"):
        parse_deployment_config({"mlflow_version": "2.22.0; id"})
