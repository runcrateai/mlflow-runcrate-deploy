"""Deterministic, collision-safe instance naming for MLflow deployments on Runcrate."""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass

DEPLOYMENT_PREFIX = "mlflow-"
GENERATION_SEP = "--"
MAX_DEPLOYMENT_NAME_LENGTH = 48

_DEPLOYMENT_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,47}\Z")
_GENERATION_RE = re.compile(r"\A[0-9a-f]{8}\Z")
_VERSIONED_INSTANCE_RE = re.compile(
    r"\Amlflow-([A-Za-z0-9][A-Za-z0-9_-]{0,47})--([0-9a-f]{8})\Z"
)


@dataclass(frozen=True)
class ParsedInstanceName:
    """Parsed components of an MLflow-managed Runcrate instance name."""

    deployment_name: str
    generation: str


def validate_deployment_name(name: str) -> str:
    """Validate and return an MLflow deployment name safe for Runcrate instances."""
    if not isinstance(name, str) or not name:
        raise ValueError("Deployment name must be a non-empty string.")
    if len(name) > MAX_DEPLOYMENT_NAME_LENGTH:
        raise ValueError(
            f"Deployment name {name!r} exceeds maximum length of {MAX_DEPLOYMENT_NAME_LENGTH} "
            "characters."
        )
    if not _DEPLOYMENT_NAME_RE.match(name):
        raise ValueError(
            f"Invalid deployment name {name!r}: must start with an ASCII letter or digit and "
            "contain only ASCII letters, digits, hyphens ('-'), or underscores ('_')."
        )
    if GENERATION_SEP in name:
        raise ValueError(
            f"Invalid deployment name {name!r}: consecutive hyphens ('--') are reserved."
        )
    if name.endswith("-"):
        raise ValueError(f"Invalid deployment name {name!r}: must not end with '-'.")
    return name


def build_instance_name(deployment_name: str, *, generation: str | None = None) -> str:
    """Build a Runcrate instance name encoding the deployment name and generation tag."""
    clean_name = validate_deployment_name(deployment_name)
    if generation is None:
        gen = secrets.token_hex(4)
    else:
        if not isinstance(generation, str) or not _GENERATION_RE.match(generation):
            raise ValueError(
                f"Invalid generation {generation!r}: expected 8 lowercase hex characters."
            )
        gen = generation
    return f"{DEPLOYMENT_PREFIX}{clean_name}{GENERATION_SEP}{gen}"


def parse_instance_name(instance_name: str) -> ParsedInstanceName | None:
    """Extract the deployment name and generation from a Runcrate instance name.

    Matches only exact ``mlflow-<name>--<8hex>`` names created by this plugin so unrelated
    customer instances (such as ``mlflow-server``) are never matched or deleted.
    """
    if not isinstance(instance_name, str) or not instance_name.startswith(DEPLOYMENT_PREFIX):
        return None

    match = _VERSIONED_INSTANCE_RE.match(instance_name)
    if not match:
        return None

    dep_name, gen = match.group(1), match.group(2)
    if GENERATION_SEP in dep_name or dep_name.endswith("-"):
        return None
    return ParsedInstanceName(deployment_name=dep_name, generation=gen)
