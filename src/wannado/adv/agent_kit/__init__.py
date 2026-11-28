"""Universal AI IDE skills & agent rule installers (AGENTS.md / Agent Skills standard + IDE adapters)."""

from __future__ import annotations

import codecs
import re
from pathlib import Path

AGENT_KIT_DIR = Path(__file__).resolve().parent
SKILL_PATH = AGENT_KIT_DIR / "SKILL.md"
TEMPLATES_DIR = AGENT_KIT_DIR / "templates"

_START_MARKER = b"<!-- wannado-adv:start -->"
_END_MARKER = b"<!-- wannado-adv:end -->"


def load_skill_text() -> str:
    """Return the canonical wannado-adv AI co-pilot SKILL.md contents."""
    return SKILL_PATH.read_text(encoding="utf-8")


def _render_marked_file(target: Path, template: Path) -> bytes:
    """Prepare a merged document; only standalone marker lines delimit managed content."""
    original = target.read_bytes() if target.exists() else b""
    bom = codecs.BOM_UTF8 if original.startswith(codecs.BOM_UTF8) else b""
    contents = original[len(bom):]
    lines = contents.splitlines(keepends=True)
    markers = []
    for index, line in enumerate(lines):
        marker = line.strip(b" \t\r\n")
        if marker in (_START_MARKER, _END_MARKER):
            markers.append((index, marker))
    body = template.read_bytes().strip().splitlines()
    if markers:
        if [marker for _, marker in markers] != [_START_MARKER, _END_MARKER]:
            raise ValueError(
                f"Invalid wannado-adv markers in {target}: expected one start line followed by one end line."
            )
        start, end = markers[0][0], markers[1][0]
        opening_line = lines[start]
        newline = opening_line[len(opening_line.rstrip(b"\r\n")):]
        prefix = b"".join(lines[:start + 1])
        suffix = b"".join(lines[end:])
        return bom + prefix + newline.join(body) + newline + suffix

    first_break = re.search(rb"\r\n|\r|\n", contents)
    newline = first_break.group() if first_break else b"\n"
    block = newline.join([_START_MARKER, *body, _END_MARKER, b""])
    separator = b""
    if contents and not contents.endswith(newline * 2):
        separator = newline if contents.endswith(newline) else newline * 2
    return original + separator + block


def install_agent_kit(
    project_dir: str | Path = ".",
    *,
    ide: str = "all",
) -> dict[str, Path]:
    """Install portable AI co-pilot skills and rules into a downstream project directory.

    Args:
        project_dir: Target repository root where AI IDE files should be written.
        ide: Target integration profile: ``"all"`` (universal open standards + IDE adapters),
            ``"universal"`` (``AGENTS.md`` + ``.agents/skills/`` only), ``"cursor"``,
            ``"antigravity"``, ``"claude"``, or ``"codex"``.
    """
    valid_ides = ("all", "universal", "cursor", "antigravity", "claude", "codex")
    if ide not in valid_ides:
        raise ValueError(f"Unsupported ide '{ide}'. Expected one of {valid_ides}.")

    root = Path(project_dir).resolve()
    skill = SKILL_PATH.read_bytes()
    planned: dict[str, tuple[Path, bytes]] = {}

    if ide in ("all", "universal", "cursor", "codex"):
        planned["universal_skill"] = (root / ".agents/skills/wannado-adv/SKILL.md", skill)

    if ide in ("all", "antigravity"):
        planned["antigravity_skill"] = (root / ".agent/skills/wannado-adv/SKILL.md", skill)

    if ide in ("all", "cursor"):
        planned["cursor_rule"] = (
            root / ".cursor/rules/wannado-adv.mdc",
            (TEMPLATES_DIR / "cursor_wannado_adv.mdc").read_bytes(),
        )

    if ide in ("all", "claude"):
        planned["claude_skill"] = (root / ".claude/skills/wannado-adv/SKILL.md", skill)
        claude_md = root / "CLAUDE.md"
        planned["claude_md"] = (claude_md, _render_marked_file(claude_md, TEMPLATES_DIR / "CLAUDE.md"))

    if ide != "claude":
        agents_md = root / "AGENTS.md"
        planned["agents_md"] = (agents_md, _render_marked_file(agents_md, TEMPLATES_DIR / "AGENTS.md"))

    for target, content in planned.values():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return {key: target for key, (target, _) in planned.items()}


__all__ = [
    "AGENT_KIT_DIR",
    "install_agent_kit",
    "load_skill_text",
]
