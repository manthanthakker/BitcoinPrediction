"""Structural PR review route and metadata gate. Never grants human approval."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

FAMILIES = frozenset({"datasets", "features", "tasks", "models", "strategies", "evaluators"})
FIELDS = frozenset({"review route", "owner", "scope", "tests", "rights", "compatibility", "rfc", "migration"})
PLACEHOLDERS = frozenset({"", "—", "-", "todo", "tbd", "none", "n/a", "na", "fill in", "<fill in>"})
FIELD = re.compile(r"^([A-Za-z ]+):\s*(.*?)\s*$")


def review_route(paths: list[str]) -> str:
    """Conservatively classify all changed paths, including old rename paths."""
    families = set()
    integration = False
    protected = False
    for path in paths:
        if not isinstance(path, str) or not path or path.startswith("/") or "\\" in path or any(ord(c) < 32 or ord(c) == 127 for c in path):
            raise ValueError("Invalid changed path")
        parts = path.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise ValueError("Invalid changed path")
        if parts[:3] == ["src", "finthesis", "components"] and len(parts) >= 5 and parts[3] in FAMILIES:
            families.add(parts[3])
        elif path == "src/finthesis/core/catalog.py":
            integration = True
        elif path == "README.md" or parts[0] in {"docs", "examples", "tests", "templates"}:
            if path == "docs/GOVERNANCE.md":
                protected = True
        else:
            protected = True
    if protected:
        return "core"
    if integration or len(families) > 1:
        return "integration"
    return "component" if families else "docs"


def validate(paths: list[str], body: str) -> list[str]:
    route = review_route(paths)
    values = {}
    errors = []
    if not isinstance(body, str):
        raise ValueError("Invalid request body")
    for line in body.splitlines():
        match = FIELD.fullmatch(line.strip())
        if match and (name := match[1].lower()) in FIELDS:
            if name in values:
                errors.append(f"Duplicate field: {name}")
            values[name] = match[2].strip()
    def required(name: str) -> None:
        if values.get(name, "").casefold() in PLACEHOLDERS:
            errors.append(f"Missing substantive field: {name}")
    for field in ("review route", "owner", "scope", "tests", "rights"):
        required(field)
    if values.get("review route", "").casefold() != route:
        errors.append(f"Review route must be {route}")
    compatibility = values.get("compatibility", "").casefold()
    if compatibility not in {"additive", "breaking", "n/a"} or (compatibility == "n/a" and route != "docs"):
        errors.append("Compatibility must be additive or breaking (n/a only for docs)")
    if route in {"core", "integration"} or compatibility == "breaking":
        required("rfc")
    if compatibility == "breaking":
        required("migration")
    return errors


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: review_gate.py request.json")
        return 2
    try:
        request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        if not isinstance(request["paths"], list) or not request["paths"]:
            raise ValueError("No changed paths")
        errors = validate(request["paths"], request["body"])
    except (OSError, ValueError, KeyError, TypeError):
        print("Invalid PR review metadata")
        return 2
    for error in errors:
        print(error)
    if not errors:
        print("Structural review metadata passed; human maintainer review remains separate.")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
