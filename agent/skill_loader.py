"""Parse SKILL.md frontmatter (YAML) + body into a dict."""

import re
from pathlib import Path

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False


_cache: dict[str, dict] = {}


def load_skill(skill_name: str) -> dict:
    if skill_name in _cache:
        return _cache[skill_name]

    skill_path = (
        Path(__file__).parent.parent / "skills" / skill_name / "SKILL.md"
    )
    if not skill_path.exists():
        raise FileNotFoundError(f"SKILL.md not found: {skill_path}")

    text = skill_path.read_text(encoding="utf-8")
    frontmatter, body = _split_frontmatter(text)

    if _HAS_YAML:
        meta = yaml.safe_load(frontmatter) or {}
    else:
        meta = _simple_yaml_parse(frontmatter)

    result = {
        "name": meta.get("name", skill_name),
        "description": meta.get("description", ""),
        "metadata": meta.get("metadata", {}),
        "body": body.strip(),
        "raw_frontmatter": frontmatter,
    }
    _cache[skill_name] = result
    return result


def _split_frontmatter(text: str) -> tuple[str, str]:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)", text, re.DOTALL)
    if m:
        return m.group(1), m.group(2)
    return "", text


def _simple_yaml_parse(text: str) -> dict:
    """Minimal YAML parser for flat key: value pairs (no nesting required)."""
    result: dict = {}
    current_key = None
    for line in text.splitlines():
        m = re.match(r"^(\w[\w_-]*):\s*(.*)", line)
        if m:
            current_key = m.group(1)
            val = m.group(2).strip()
            result[current_key] = val if val else {}
        elif current_key and line.startswith("  "):
            pass  # skip nested for now
    return result
