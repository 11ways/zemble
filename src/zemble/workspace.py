"""Shared facts that identify a declared Zemble workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: Where a workspace declares its module map, relative to its root.
HOME_CONFIG_RELATIVE_PATH = ".zemble/home.toml"

#: The declaration's table of facts about indexing the root itself.
INDEX_SECTION = "index"
#: The key in it naming, in megabytes, the source one build of the root may chunk.
WORK_LIMIT_KEY = "work_limit_mb"


def resolve_home_root(path: str | Path) -> Path:
    """Resolve a home query to the nearest ancestor declaring its module boundaries."""
    requested = Path(path).expanduser().resolve()
    for candidate in (requested, *requested.parents):
        # Present but malformed declarations still select this boundary; loading
        # them must refuse, never silently fall through to a different workspace.
        declaration = candidate / HOME_CONFIG_RELATIVE_PATH
        if declaration.exists() or declaration.is_symlink():
            return candidate
    return requested


def parse_work_limit_mb(raw: dict[str, Any], source: Path) -> int | None:
    """Read the work ceiling a decoded declaration names in its [index] table.

    :param raw: The decoded declaration.
    :param source: The declaration file, named in a refusal.
    :return: The ceiling in megabytes, or None when the declaration names none.
    :raises ValueError: If [index] is no table, holds another key, or the ceiling is no positive integer: a ceiling
        nobody can read is refused, never replaced by the default.
    """
    section = raw.get(INDEX_SECTION)
    if section is None:
        return None
    if not isinstance(section, dict):
        raise ValueError(f"{source}: [{INDEX_SECTION}] must be a table")
    unknown = set(section) - {WORK_LIMIT_KEY}
    if unknown:
        raise ValueError(f"{source}: unknown key(s) in [{INDEX_SECTION}]: {', '.join(sorted(unknown))}")
    value = section.get(WORK_LIMIT_KEY)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{source}: {INDEX_SECTION}.{WORK_LIMIT_KEY} must be a positive whole number of megabytes")
    return value


def declared_work_limit_mb(root: str | Path) -> int | None:
    """Return the work ceiling, in megabytes, that the root's OWN declaration names, or None.

    Only the root's own file counts: a sub-path of a workspace is a smaller build than the one its ancestor declared.

    :param root: The directory a build would index.
    :raises ValueError: If the declaration cannot be read or names a malformed ceiling.
    """
    import tomllib

    path = Path(root) / HOME_CONFIG_RELATIVE_PATH
    if not path.is_file():
        return None
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"{path}: {error}") from error
    return parse_work_limit_mb(raw, path)


__all__ = [
    "HOME_CONFIG_RELATIVE_PATH",
    "INDEX_SECTION",
    "WORK_LIMIT_KEY",
    "declared_work_limit_mb",
    "parse_work_limit_mb",
    "resolve_home_root",
]
