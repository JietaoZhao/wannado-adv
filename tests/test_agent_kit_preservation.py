from pathlib import Path

import pytest

from wannado.adv.agent_kit import install_agent_kit

START = b"<!-- wannado-adv:start -->"
END = b"<!-- wannado-adv:end -->"


@pytest.mark.parametrize("filename,profile", [("AGENTS.md", "universal"), ("CLAUDE.md", "claude")])
@pytest.mark.parametrize("closing_eol", [b"\r\n", b""])
def test_update_preserves_surrounding_bytes(tmp_path: Path, filename: str, profile: str, closing_eol: bytes):
    target = tmp_path / filename
    prefix = "前置规则\r\n\r\n".encode() + b"Example: `" + START + b"`\r\n"
    suffix = b"\r\n\r\nuntouched\nlast line" if closing_eol else b""
    target.write_bytes(prefix + START + b"\r\nold block\r\n" + END + closing_eol + suffix)

    install_agent_kit(tmp_path, ide=profile)
    updated = target.read_bytes()
    assert updated.startswith(prefix + START + b"\r\n")
    assert updated.endswith(END + closing_eol + suffix)
    managed = updated[len(prefix):updated.rindex(END)]
    assert b"old block" not in managed
    assert b"\n" not in managed.replace(b"\r\n", b"")
    install_agent_kit(tmp_path, ide=profile)
    assert target.read_bytes() == updated


def test_append_treats_inline_examples_as_user_text(tmp_path: Path):
    target = tmp_path / "AGENTS.md"
    original = b"Use `" + START + b"` and `" + END + b"` here.\r\nNo trailing newline."
    target.write_bytes(original)
    install_agent_kit(tmp_path, ide="codex")
    updated = target.read_bytes()
    assert updated.startswith(original + b"\r\n\r\n" + START + b"\r\n")
    assert updated.endswith(END + b"\r\n")
    install_agent_kit(tmp_path, ide="codex")
    assert target.read_bytes() == updated


@pytest.mark.parametrize(
    "profile,filename",
    [("universal", "AGENTS.md"), ("antigravity", "AGENTS.md"), ("cursor", "AGENTS.md"),
     ("codex", "AGENTS.md"), ("claude", "CLAUDE.md"), ("all", "AGENTS.md"), ("all", "CLAUDE.md")],
)
@pytest.mark.parametrize(
    "markers", [(START,), (END,), (END, START), (START, START, END), (START, END, START, END)]
)
def test_invalid_markers_reject_the_entire_install(
    tmp_path: Path, profile: str, filename: str, markers: tuple[bytes, ...],
):
    for name in ("AGENTS.md", "CLAUDE.md"):
        (tmp_path / name).write_bytes(b"Project rules\r\n")
    (tmp_path / filename).write_bytes(b"\r\n".join(markers))
    skill = tmp_path / ".agents" / "skills" / "wannado-adv" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_bytes(b"Installed version to keep\r\n")
    before = {p: p.read_bytes() if p.is_file() else None for p in tmp_path.rglob("*")}
    with pytest.raises(ValueError, match=filename):
        install_agent_kit(tmp_path, ide=profile)
    assert {p: p.read_bytes() if p.is_file() else None for p in tmp_path.rglob("*")} == before


def test_init_agent_cli_identifies_file_and_invalid_markers(tmp_path, capsys):
    from wannado.adv.cli import main

    target = tmp_path / "AGENTS.md"
    target.write_bytes(START + b"\nUser-owned text\n")
    assert main(["init-agent", "--dir", str(tmp_path), "--ide", "universal"]) != 0
    error = capsys.readouterr().err
    assert str(target) in error and "one start line followed by one end line" in error
    assert "Traceback" not in error
    assert list(tmp_path.iterdir()) == [target]
