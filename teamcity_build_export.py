#!/usr/bin/env python3
"""
Export one TeamCity Build Configuration into a structured JSON document.

The exporter:
  * downloads build metadata and all major configuration collections;
  * resolves VCS root entries to full VCS root definitions;
  * preserves raw TeamCity JSON responses;
  * creates a normalized summary useful for migration/analysis;
  * redacts likely secrets by default.

Requirements:
    python -m pip install requests

Examples:
    export TEAMCITY_URL="https://teamcity.example.com"
    export TEAMCITY_TOKEN="replace-me"

    python teamcity_build_export.py \
        --build-type-id MyProject_MyBuild \
        --output MyProject_MyBuild.json

    # Internal CA:
    python teamcity_build_export.py \
        --build-type-id MyProject_MyBuild \
        --ca-bundle /path/to/company-ca.pem

    # Deliberately keep unmasked values returned by TeamCity:
    python teamcity_build_export.py \
        --build-type-id MyProject_MyBuild \
        --include-sensitive
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


LOG = logging.getLogger("teamcity-export")

# Major BuildType subresources exposed by TeamCity REST API.
SUBRESOURCES: dict[str, str] = {
    "parameters": "parameters",
    "settings": "settings",
    "steps": "steps",
    "features": "features",
    "triggers": "triggers",
    "vcs_root_entries": "vcs-root-entries",
    "snapshot_dependencies": "snapshot-dependencies",
    "artifact_dependencies": "artifact-dependencies",
    "agent_requirements": "agent-requirements",
}

# These names may contain secrets even when TeamCity does not mark them as secure.
SECRET_NAME_RE = re.compile(
    r"(?:^|[._-])("
    r"password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|"
    r"private[_-]?key|client[_-]?secret|credential|authorization|"
    r"bearer|connection[_-]?string"
    r")(?:$|[._-])",
    re.IGNORECASE,
)

MASKED_VALUE_RE = re.compile(r"^\*{3,}$")


class TeamCityError(RuntimeError):
    """Raised when TeamCity cannot satisfy an export request."""


class TeamCityClient:
    def __init__(
        self,
        base_url: str,
        token: str,
        verify: bool | str = True,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "User-Agent": "teamcity-build-export/1.0",
            }
        )
        self.session.verify = verify

        retries = Retry(
            total=4,
            connect=4,
            read=4,
            status=4,
            backoff_factor=0.7,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True,
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retries))
        self.session.mount("http://", HTTPAdapter(max_retries=retries))

    def url(self, path: str) -> str:
        return urljoin(self.base_url, path.lstrip("/"))

    def get_json(
        self,
        path: str,
        *,
        fields: str | None = None,
        optional: bool = False,
    ) -> Any:
        params = {"fields": fields} if fields else None
        url = self.url(path)
        LOG.debug("GET %s", url)

        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
        except requests.RequestException as exc:
            raise TeamCityError(f"Request failed for {url}: {exc}") from exc

        if optional and response.status_code in (400, 404, 405):
            LOG.warning(
                "Optional endpoint unavailable: %s returned HTTP %s",
                path,
                response.status_code,
            )
            return None

        if response.status_code == 401:
            raise TeamCityError(
                "TeamCity returned HTTP 401. Check TEAMCITY_TOKEN and token permissions."
            )
        if response.status_code == 403:
            raise TeamCityError(
                f"TeamCity returned HTTP 403 for {path}. "
                "The token lacks permission to view this configuration or subresource."
            )
        if response.status_code == 404:
            raise TeamCityError(
                f"TeamCity returned HTTP 404 for {path}. "
                "Check the server URL and Build Configuration ID."
            )

        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            body = response.text.strip().replace("\n", " ")[:500]
            raise TeamCityError(
                f"GET {url} failed with HTTP {response.status_code}: {body}"
            ) from exc

        if not response.content:
            return None

        try:
            return response.json()
        except ValueError as exc:
            content_type = response.headers.get("Content-Type", "")
            body = response.text.strip().replace("\n", " ")[:500]
            raise TeamCityError(
                f"Expected JSON from {url}, received {content_type!r}: {body}"
            ) from exc


def build_type_path(build_type_id: str, suffix: str = "") -> str:
    # TeamCity locators are written as id:<value>. quote() protects URL-special chars.
    locator = quote(f"id:{build_type_id}", safe=":,()")
    base = f"/app/rest/buildTypes/{locator}"
    return f"{base}/{suffix.lstrip('/')}" if suffix else base


def list_items(payload: Any, preferred_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    """Extract a TeamCity collection regardless of minor API naming differences."""
    if payload is None:
        return []
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        return []

    for key in preferred_keys:
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
        if isinstance(value, dict):
            return [value]

    # TeamCity collection objects typically contain count/href plus one list field.
    candidates = [
        value
        for key, value in payload.items()
        if key not in {"count", "href", "nextHref", "prevHref"}
        and isinstance(value, list)
    ]
    if len(candidates) == 1:
        return [item for item in candidates[0] if isinstance(item, dict)]

    return []


def properties_to_dict(entity: Any) -> dict[str, Any]:
    """Convert TeamCity's {properties:{property:[...]}} form to a simple mapping."""
    if not isinstance(entity, dict):
        return {}

    properties = entity.get("properties", entity)
    if not isinstance(properties, dict):
        return {}

    raw = properties.get("property", [])
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return {}

    result: dict[str, Any] = {}
    for prop in raw:
        if not isinstance(prop, dict):
            continue
        name = prop.get("name")
        if name is None:
            continue
        result[str(name)] = prop.get("value")
    return result


def extract_vcs_root_id(entry: dict[str, Any]) -> str | None:
    """Find a VCS root ID in common VcsRootEntry response shapes."""
    vcs_root = entry.get("vcs-root") or entry.get("vcsRoot")
    if isinstance(vcs_root, dict) and vcs_root.get("id"):
        return str(vcs_root["id"])

    for key in ("vcsRootId", "vcs-root-id"):
        if entry.get(key):
            return str(entry[key])

    href = entry.get("href")
    if isinstance(href, str):
        match = re.search(r"/vcs-roots/id:([^/?]+)", href)
        if match:
            return match.group(1)

    return None


def normalize_property_entities(
    payload: Any,
    item_keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in list_items(payload, item_keys):
        normalized.append(
            {
                "id": item.get("id"),
                "name": item.get("name"),
                "type": item.get("type"),
                "disabled": item.get("disabled"),
                "inherited": item.get("inherited"),
                "properties": properties_to_dict(item),
            }
        )
    return normalized


def normalize_parameters(payload: Any) -> dict[str, Any]:
    items = list_items(payload, ("property", "parameter"))
    result: dict[str, Any] = {}
    for item in items:
        name = item.get("name")
        if name is not None:
            result[str(name)] = item.get("value")
    return result


def normalize_export(raw: dict[str, Any]) -> dict[str, Any]:
    build = raw.get("build_type") or {}

    vcs_entries = list_items(
        raw.get("vcs_root_entries"),
        ("vcs-root-entry", "vcsRootEntry"),
    )
    vcs_roots_by_id = raw.get("resolved_vcs_roots") or {}

    normalized_vcs: list[dict[str, Any]] = []
    for entry in vcs_entries:
        root_id = extract_vcs_root_id(entry)
        root = vcs_roots_by_id.get(root_id, {}) if root_id else {}
        normalized_vcs.append(
            {
                "entry_id": entry.get("id"),
                "vcs_root_id": root_id,
                "checkout_rules": entry.get("checkout-rules")
                or entry.get("checkoutRules"),
                "entry": entry,
                "root": {
                    "id": root.get("id"),
                    "name": root.get("name"),
                    "vcs_name": root.get("vcsName")
                    or root.get("vcs-name")
                    or root.get("type"),
                    "project": root.get("project"),
                    "properties": properties_to_dict(root),
                },
            }
        )

    return {
        "identity": {
            "id": build.get("id"),
            "name": build.get("name"),
            "description": build.get("description"),
            "project_id": build.get("projectId"),
            "project_name": build.get("projectName"),
            "paused": build.get("paused"),
            "template": build.get("template"),
            "inherited": build.get("inherited"),
            "href": build.get("href"),
            "web_url": build.get("webUrl"),
        },
        "parameters": normalize_parameters(raw.get("parameters")),
        "settings": normalize_parameters(raw.get("settings")),
        "vcs": normalized_vcs,
        "steps": normalize_property_entities(raw.get("steps"), ("step",)),
        "triggers": normalize_property_entities(raw.get("triggers"), ("trigger",)),
        "features": normalize_property_entities(raw.get("features"), ("feature",)),
        "agent_requirements": normalize_property_entities(
            raw.get("agent_requirements"),
            ("agent-requirement", "agentRequirement"),
        ),
        # Dependency shapes are rich and version-dependent; retain them losslessly.
        "snapshot_dependencies": list_items(
            raw.get("snapshot_dependencies"),
            ("snapshot-dependency", "snapshotDependency"),
        ),
        "artifact_dependencies": list_items(
            raw.get("artifact_dependencies"),
            ("artifact-dependency", "artifactDependency"),
        ),
    }


def is_secret_context(path: tuple[str, ...], node: dict[str, Any]) -> bool:
    names: list[str] = list(path)
    for key in ("name", "key", "id"):
        value = node.get(key)
        if isinstance(value, str):
            names.append(value)

    return any(SECRET_NAME_RE.search(name) for name in names)


def redact_secrets(value: Any, path: tuple[str, ...] = ()) -> Any:
    """
    Recursively redact likely credentials while retaining TeamCity's own masked values.

    This is heuristic. Review exported files before sharing them.
    """
    if isinstance(value, list):
        return [redact_secrets(item, path) for item in value]

    if not isinstance(value, dict):
        return value

    secret_context = is_secret_context(path, value)
    result: dict[str, Any] = {}

    for key, child in value.items():
        key_str = str(key)
        child_path = path + (key_str,)

        should_redact = bool(SECRET_NAME_RE.search(key_str)) or (
            secret_context and key_str.lower() in {"value", "defaultvalue"}
        )

        if should_redact and child is not None:
            if isinstance(child, str) and MASKED_VALUE_RE.match(child):
                result[key] = child
            else:
                result[key] = "<REDACTED>"
        else:
            result[key] = redact_secrets(child, child_path)

    return result


def export_build(
    client: TeamCityClient,
    build_type_id: str,
) -> dict[str, Any]:
    # fields=* asks TeamCity to expand what this server version supports.
    # Dedicated endpoints below are still fetched because "*" may not recursively
    # expand every nested entity.
    build = client.get_json(build_type_path(build_type_id), fields="*")

    raw: dict[str, Any] = {"build_type": build}
    for output_key, endpoint in SUBRESOURCES.items():
        LOG.info("Exporting %s", output_key)
        raw[output_key] = client.get_json(
            build_type_path(build_type_id, endpoint),
            fields="*",
            optional=True,
        )

    # Resolve every referenced VCS root to its complete definition.
    entries = list_items(
        raw.get("vcs_root_entries"),
        ("vcs-root-entry", "vcsRootEntry"),
    )
    resolved: dict[str, Any] = {}
    for entry in entries:
        vcs_root_id = extract_vcs_root_id(entry)
        if not vcs_root_id or vcs_root_id in resolved:
            continue

        LOG.info("Resolving VCS root %s", vcs_root_id)
        locator = quote(f"id:{vcs_root_id}", safe=":,()")
        root = client.get_json(
            f"/app/rest/vcs-roots/{locator}",
            fields="*",
            optional=True,
        )
        if root is not None:
            resolved[vcs_root_id] = root

    raw["resolved_vcs_roots"] = resolved

    exported_at = dt.datetime.now(dt.timezone.utc).isoformat()
    return {
        "schema": "teamcity-build-export/v1",
        "exported_at_utc": exported_at,
        "source": {
            "teamcity_url": client.base_url.rstrip("/"),
            "build_type_id": build_type_id,
        },
        "normalized": normalize_export(raw),
        "raw": raw,
        "notes": [
            "Values inherited from templates may depend on TeamCity version and permissions.",
            "Password-type parameters can be masked by TeamCity and cannot be recovered through REST.",
            "Review this file for organization-specific secrets before sharing it.",
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a TeamCity Build Configuration to structured JSON."
    )
    parser.add_argument(
        "--url",
        default=os.getenv("TEAMCITY_URL"),
        help="TeamCity base URL; defaults to TEAMCITY_URL.",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("TEAMCITY_TOKEN"),
        help="TeamCity access token; defaults to TEAMCITY_TOKEN.",
    )
    parser.add_argument(
        "--build-type-id",
        required=True,
        help="Build Configuration ID, for example MyProject_MyBuild (not display name).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON path; defaults to <build-type-id>.teamcity.json.",
    )
    parser.add_argument(
        "--ca-bundle",
        type=Path,
        help="PEM file containing your internal CA certificate.",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Disable TLS certificate validation. Avoid except for controlled testing.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--include-sensitive",
        action="store_true",
        help="Do not apply heuristic secret redaction.",
    )
    parser.add_argument(
        "--pretty",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pretty-print JSON (default: true).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase logging verbosity.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if not args.url:
        LOG.error("TeamCity URL is required via --url or TEAMCITY_URL.")
        return 2
    if not args.token:
        LOG.error("TeamCity token is required via --token or TEAMCITY_TOKEN.")
        return 2
    if args.insecure and args.ca_bundle:
        LOG.error("--insecure and --ca-bundle cannot be used together.")
        return 2
    if args.ca_bundle and not args.ca_bundle.is_file():
        LOG.error("CA bundle does not exist: %s", args.ca_bundle)
        return 2

    verify: bool | str
    if args.insecure:
        verify = False
        requests.packages.urllib3.disable_warnings(  # type: ignore[attr-defined]
            requests.packages.urllib3.exceptions.InsecureRequestWarning  # type: ignore[attr-defined]
        )
    elif args.ca_bundle:
        verify = str(args.ca_bundle)
    else:
        verify = True

    output = args.output or Path(f"{args.build_type_id}.teamcity.json")

    try:
        client = TeamCityClient(
            base_url=args.url,
            token=args.token,
            verify=verify,
            timeout=args.timeout,
        )
        document = export_build(client, args.build_type_id)
        if not args.include_sensitive:
            document = redact_secrets(copy.deepcopy(document))

        output.parent.mkdir(parents=True, exist_ok=True)
        temp_output = output.with_suffix(output.suffix + ".tmp")
        with temp_output.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(
                document,
                handle,
                ensure_ascii=False,
                indent=2 if args.pretty else None,
                sort_keys=False,
            )
            handle.write("\n")
        temp_output.replace(output)

    except (TeamCityError, OSError) as exc:
        LOG.error("%s", exc)
        return 1

    LOG.info("Export written to %s", output.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
