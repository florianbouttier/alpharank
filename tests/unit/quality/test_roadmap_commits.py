"""Use real Git repositories to check the staged and published task contract."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from alpharank.quality.roadmap_commits import validate_commit, validate_staged

_ROOT = Path(__file__).resolve().parents[3]
_HEADER = """# Roadmap

## 2. Priorités actives

| Ordre | TASK-ID maître | Travail | Détail lié | Statut |
| ---: | --- | --- | --- | --- |
"""
_OLD = "| 1 | `DOC-001` | publier | preuve | fait |\n"
_NEW = "| 3 | `GIT-004` | valider | preuve | fait |\n"
_DETAILS = "\n## 3. Journal\n\n| 2 | `DOC-002` | archive | preuve | fait |\n"
_MESSAGE = """feat(GIT-004): vérifie la publication

Validation:
- Test du contrat.

Roadmap-Task: GIT-004
Data-Impact: none
"""


def _git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=check)


def _stage(root: Path, rows: str) -> None:
    (root / "ROADMAP.md").write_text(_HEADER + rows + _DETAILS, encoding="utf-8")
    _git(root, "add", "ROADMAP.md")


def _repository(root: Path) -> None:
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "commit.gpgsign", "false")
    _stage(root, _OLD + _NEW.replace("fait", "en cours"))
    _git(root, "commit", "-qm", "historical baseline")


def test_only_the_staged_master_table_counts(tmp_path: Path) -> None:
    _repository(tmp_path)
    _stage(tmp_path, _OLD + _NEW)
    (tmp_path / "ROADMAP.md").write_text("unrelated draft", encoding="utf-8")
    assert validate_staged(tmp_path, _MESSAGE + "\n# Git comment\n") == "GIT-004"
    _git(tmp_path, "commit", "-qm", _MESSAGE)
    assert validate_commit(tmp_path, "HEAD") == "GIT-004"
    with pytest.raises(ValueError, match="fait"):
        validate_staged(tmp_path, _MESSAGE)


@pytest.mark.parametrize(
    "message",
    [
        _MESSAGE.replace("feat(", "unknown("),
        _MESSAGE.replace("feat(GIT-004)", "feat(GIT-005)"),
        _MESSAGE.replace("Roadmap-Task: GIT-004\n", ""),
        _MESSAGE.replace("Data-Impact", "\nData-Impact"),
        _MESSAGE + "Roadmap-Task: GIT-004\n",
        _MESSAGE.replace("Validation:", "Roadmap-Task: DOC-001\n\nValidation:"),
    ],
    ids=["type", "mismatch", "missing", "detached", "duplicate", "extra"],
)
def test_invalid_subject_or_detached_trailer(tmp_path: Path, message: str) -> None:
    _repository(tmp_path)
    _stage(tmp_path, _OLD + _NEW)
    with pytest.raises(ValueError, match="sujet|Roadmap-Task"):
        validate_staged(tmp_path, message)


@pytest.mark.parametrize(
    "rows",
    [
        _OLD,
        _OLD + _NEW.replace("fait", "prêt à committer"),
        _NEW,
        _OLD + _NEW + _NEW,
        _OLD + _NEW + _NEW.replace("GIT-004", "GIT-005"),
        _OLD + _NEW.replace("GIT-004", "GIT-005"),
    ],
    ids=["missing", "pending", "regression", "duplicate", "multiple", "other"],
)
def test_unrelated_duplicate_or_multiple_completions_are_rejected(
    tmp_path: Path, rows: str
) -> None:
    _repository(tmp_path)
    _stage(tmp_path, rows)
    (tmp_path / "ROADMAP.md").write_text(_HEADER + _OLD + _NEW, encoding="utf-8")
    with pytest.raises(ValueError, match="ROADMAP"):
        validate_staged(tmp_path, _MESSAGE)


def _install_hooks(root: Path) -> None:
    directory = root / "scripts/quality"
    directory.mkdir(parents=True)
    shutil.copytree(_ROOT / "scripts/quality/hooks", directory / "hooks")
    shutil.copy2(_ROOT / "scripts/quality/check_roadmap.py", directory)
    (root / ".venv/bin").mkdir(parents=True)
    (root / ".venv/bin/python").symlink_to(sys.executable)
    _git(root, "config", "core.hooksPath", "scripts/quality/hooks")


def test_commit_hook_blocks_an_invalid_message_then_accepts_a_new_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _repository(tmp_path)
    _install_hooks(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(_ROOT / "src"))
    _stage(tmp_path, _OLD + _NEW + _NEW.replace("GIT-004", "GIT-005").replace("fait", "à faire"))
    failed = _git(tmp_path, "commit", "-qm", _MESSAGE.replace("Data-", "\nData-"), check=False)
    assert failed.returncode != 0 and "Roadmap-Task" in failed.stderr
    _git(tmp_path, "commit", "-qm", _MESSAGE)
    assert _git(tmp_path, "rev-list", "--count", "HEAD").stdout.strip() == "2"
