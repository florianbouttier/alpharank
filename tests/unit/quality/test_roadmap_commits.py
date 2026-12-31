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


def _two_commits(root: Path, first: str = _MESSAGE) -> str:
    _repository(root)
    base = _git(root, "rev-parse", "HEAD").stdout.strip()
    _stage(root, _OLD + _NEW)
    _git(root, "commit", "-qm", first)
    _stage(root, _OLD + _NEW + _NEW.replace("3 | `GIT-004", "4 | `GIT-005"))
    _git(root, "commit", "-qm", _MESSAGE.replace("GIT-004", "GIT-005"))
    return base


def test_range_checks_every_commit_but_excludes_historical_base(tmp_path: Path) -> None:
    from alpharank.quality.roadmap_commits import validate_range

    base = _two_commits(tmp_path)
    assert validate_range(tmp_path, base, "HEAD") == ["GIT-004", "GIT-005"]
    assert validate_range(tmp_path, "HEAD^", "HEAD") == ["GIT-005"]
    assert validate_range(tmp_path, "0" * 40, "HEAD") == ["GIT-005"]
    with pytest.raises(ValueError):
        validate_range(tmp_path, "missing-reference", "HEAD")


@pytest.mark.parametrize("valid", [False, True])
def test_pre_push_checks_intermediate_changes_before_updating_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, valid: bool
) -> None:
    root = tmp_path / "work"
    root.mkdir()
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "--bare", "-q", "-b", "main", str(remote))
    first = _MESSAGE if valid else _MESSAGE.replace("Data-Impact", "\nData-Impact")
    base = _two_commits(root, first)
    _git(root, "remote", "add", "origin", str(remote))
    _git(root, "push", "-q", "origin", f"{base}:refs/heads/main")
    _install_hooks(root)
    monkeypatch.setenv("PYTHONPATH", str(_ROOT / "src"))
    result = _git(root, "push", "origin", "main", check=False)
    assert (result.returncode == 0) == valid, result.stderr
    if not valid:
        assert "Roadmap-Task" in result.stderr
    else:
        assert "Fichiers locaux hors du push" in result.stderr
    expected = _git(root, "rev-parse", "main").stdout.strip() if valid else base
    assert _git(remote, "rev-parse", "main").stdout.strip() == expected


def test_ci_checks_real_pr_head_and_push_range() -> None:
    workflow = (_ROOT / ".github/workflows/methodology-validation.yml").read_text(encoding="utf-8")
    job = workflow.split("  portfolio-integration:", 1)[0]
    assert "fetch-depth: 0" in job
    assert "github.event.pull_request.base.sha || github.event.before" in job
    assert "github.event.pull_request.head.sha || github.sha" in job
    assert 'check_roadmap.py --range "$BASE" "$TIP"' in job


def _published(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    root.mkdir()
    _two_commits(root)
    remote = tmp_path / "origin.git"
    _git(tmp_path, "init", "--bare", "-q", "-b", "main", str(remote))
    _git(root, "remote", "add", "origin", str(remote))
    _git(root, "push", "-q", "origin", "main")
    return root


def test_handoff_matches_requested_tasks_to_published_commits(tmp_path: Path) -> None:
    from alpharank.quality.roadmap_commits import validate_handoff

    root = _published(tmp_path)
    assert validate_handoff(root, ["GIT-004", "GIT-005"]) == {
        "GIT-004": _git(root, "rev-parse", "HEAD^").stdout.strip(),
        "GIT-005": _git(root, "rev-parse", "HEAD").stdout.strip(),
    }
    with pytest.raises(ValueError, match="GIT-006"):
        validate_handoff(root, ["GIT-006"])
    with pytest.raises(ValueError, match="Commit unique"):
        validate_handoff(root, ["DOC-001"])


@pytest.mark.parametrize("kind", ["staged", "unstaged", "untracked"])
def test_handoff_reports_local_work_without_touching_it(tmp_path: Path, kind: str) -> None:
    from alpharank.quality.roadmap_commits import validate_handoff

    root = _published(tmp_path)
    filename = "other.txt" if kind == "untracked" else "ROADMAP.md"
    (root / filename).write_text("work in progress", encoding="utf-8")
    if kind == "staged":
        _git(root, "add", filename)
    before = _git(root, "status", "--short").stdout
    with pytest.raises(ValueError, match=filename):
        validate_handoff(root, ["GIT-005"])
    assert _git(root, "status", "--short").stdout == before
    assert (root / filename).read_text(encoding="utf-8") == "work in progress"


def test_handoff_checks_live_origin_even_when_tracking_ref_matches(tmp_path: Path) -> None:
    from alpharank.quality.roadmap_commits import validate_handoff

    root = _published(tmp_path)
    other = tmp_path / "other"
    _git(tmp_path, "clone", "-q", str(tmp_path / "origin.git"), str(other))
    _git(
        other,
        "-c",
        "user.name=Other",
        "-c",
        "user.email=other@example.invalid",
        "commit",
        "--allow-empty",
        "--no-gpg-sign",
        "-qm",
        "concurrent work",
    )
    _git(other, "push", "-q", "origin", "main")
    assert _git(root, "rev-parse", "HEAD").stdout == _git(root, "rev-parse", "origin/main").stdout
    with pytest.raises(ValueError, match="origin/main"):
        validate_handoff(root, ["GIT-004"])


def test_handoff_detects_unpushed_commit_and_wrong_branch(tmp_path: Path) -> None:
    from alpharank.quality.roadmap_commits import validate_handoff

    root = _published(tmp_path)
    _git(root, "commit", "--allow-empty", "-qm", "unpublished")
    with pytest.raises(ValueError, match="origin/main"):
        validate_handoff(root, ["GIT-005"])
    _git(root, "switch", "-qc", "experiment")
    with pytest.raises(ValueError, match="branche"):
        validate_handoff(root, ["GIT-005"])


def _journal(root: Path, rows: str) -> None:
    path = root / "docs/activity.md"
    path.parent.mkdir(exist_ok=True)
    header = _HEADER.replace("## 2. Priorités actives", "## Tâches terminées")
    path.write_text(header + rows, encoding="utf-8")
    _git(root, "add", "docs/activity.md")


def test_split_keeps_index_history_and_handoff_in_sync(tmp_path: Path) -> None:
    from alpharank.quality.roadmap_commits import validate_handoff

    root = _published(tmp_path)
    current = _OLD + _NEW + _NEW.replace("3 | `GIT-004", "4 | `GIT-005")
    task = _NEW.replace("3 | `GIT-004", "5 | `GIT-006")
    _stage(root, task.replace("GIT-006", "GIT-007").replace("fait", "à faire"))
    _journal(root, current + task)
    (root / "docs/activity.md").write_text("draft", encoding="utf-8")
    message = _MESSAGE.replace("GIT-004", "GIT-006")
    assert validate_staged(root, message) == "GIT-006"
    _journal(root, current + task)
    _git(root, "commit", "-qm", message)
    _stage(root, "")
    _journal(root, current + task + task.replace("GIT-006", "GIT-007"))
    _git(root, "commit", "-qm", message.replace("GIT-006", "GIT-007"))
    _git(root, "push", "-q", "origin", "main")
    assert validate_commit(root, "HEAD^^") == "GIT-005"
    assert validate_commit(root, "HEAD^") == "GIT-006"
    assert validate_commit(root, "HEAD") == "GIT-007"
    tasks = ["GIT-004", "GIT-005", "GIT-006", "GIT-007"]
    assert list(validate_handoff(root, tasks)) == tasks


@pytest.mark.parametrize(
    ("active", "journal"),
    [
        ("", _NEW),
        (_NEW.replace("fait", "à faire"), _OLD + _NEW),
        ("", _OLD + _NEW.replace("fait", "en cours")),
        (_NEW, _OLD),
        ("", _OLD + _NEW.replace("GIT-004", "GIT-005")),
        ("", _OLD + _NEW + _NEW),
    ],
    ids=["lost-history", "duplicate-id", "pending-journal", "done-active", "lost-open", "repeat"],
)
def test_invalid_split_fails_closed(tmp_path: Path, active: str, journal: str) -> None:
    _repository(tmp_path)
    _stage(tmp_path, active)
    _journal(tmp_path, journal)
    with pytest.raises(ValueError, match="ROADMAP|activity"):
        validate_staged(tmp_path, _MESSAGE)


_RECOMMENDATIONS = "docs/research/recommendations.md"
_FIRST = """# Recommandations

## RECO-001

- **Diffusion** 2026-01-02
- **Signal** 2025-12-31, janvier 2026
- **Statut** recherche
- **Filiation** origine
- **Motif** Proposition initiale
- **Méthode** Pondération égale
- **Cible** A 50 %, B 50 %
- **Sources** [Décision](decision.md)
- **Empreinte** `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa`
- **Limites** Hors coûts
"""
_CORRECTION = (
    _FIRST[_FIRST.index("\n## ") :]
    .replace("RECO-001", "RECO-002")
    .replace("origine", "corrige RECO-001")
)


def _stage_history(root: Path, text: str) -> None:
    path = root / _RECOMMENDATIONS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    _git(root, "add", _RECOMMENDATIONS)


def _with_first_recommendation(root: Path) -> None:
    _repository(root)
    _git(root, "config", "core.autocrlf", "false")
    row = _NEW.replace("3 | `GIT-004", "4 | `RECO-001")
    _stage(root, _NEW.replace("fait", "en cours"))
    _journal(root, _OLD + row)
    _stage_history(root, _FIRST)
    message = _MESSAGE.replace("GIT-004", "RECO-001")
    assert validate_staged(root, message) == "RECO-001"
    _git(root, "commit", "-qm", message)
    _journal(root, _OLD + row + row.replace("4 | `RECO-001", "5 | `RECO-002"))


def test_same_day_correction_appends_and_ignores_unstaged_changes(tmp_path: Path) -> None:
    _with_first_recommendation(tmp_path)
    _stage_history(tmp_path, _FIRST + _CORRECTION)
    (tmp_path / _RECOMMENDATIONS).write_text("draft", encoding="utf-8")
    message = _MESSAGE.replace("GIT-004", "RECO-002")
    assert validate_staged(tmp_path, message) == "RECO-002"
    _git(tmp_path, "commit", "-qm", message)
    assert validate_commit(tmp_path, "HEAD") == "RECO-002"
    assert validate_commit(tmp_path, "HEAD^") == "RECO-001"


def test_push_detects_a_temporary_rewrite_of_an_earlier_recommendation(tmp_path: Path) -> None:
    from alpharank.quality.roadmap_commits import validate_range

    _with_first_recommendation(tmp_path)
    _stage_history(tmp_path, _FIRST.replace("A 50 %", "A 40 %") + _CORRECTION)
    _git(tmp_path, "commit", "-qm", _MESSAGE.replace("GIT-004", "RECO-002"))
    changed = _git(tmp_path, "rev-parse", "HEAD").stdout.strip()
    _stage_history(tmp_path, _FIRST + _CORRECTION)
    _stage(tmp_path, "")
    journal = tmp_path / "docs/activity.md"
    journal.write_text(journal.read_text(encoding="utf-8") + _NEW, encoding="utf-8")
    _git(tmp_path, "commit", "-qam", _MESSAGE)
    with pytest.raises(ValueError, match=rf"{changed[:12]}.*historique"):
        validate_range(tmp_path, "HEAD^^", "HEAD")


@pytest.mark.parametrize(
    "history",
    [
        _FIRST,
        _FIRST.replace("A 50 %", "A 40 %") + _CORRECTION,
        _FIRST.replace("\n", "\r\n") + _CORRECTION,
        _FIRST + _CORRECTION.replace("RECO-002", "RECO-001"),
        _FIRST + _CORRECTION * 2,
        _FIRST + _CORRECTION.replace("corrige RECO-001", "corrige RECO-003"),
        _FIRST + _CORRECTION.replace("**Cible**", "**Autre**"),
        _FIRST + _CORRECTION.replace("a" * 64, "invalid"),
        _FIRST + _CORRECTION.replace("2026-01-02", "2026-02-31"),
    ],
    ids=["omitted", "rewrite", "crlf", "wrong-id", "double", "parent", "field", "hash", "date"],
)
def test_recommendation_requires_one_complete_append(tmp_path: Path, history: str) -> None:
    _with_first_recommendation(tmp_path)
    _stage_history(tmp_path, history)
    with pytest.raises(ValueError, match="recommendations"):
        validate_staged(tmp_path, _MESSAGE.replace("GIT-004", "RECO-002"))


@pytest.mark.parametrize("change", ["delete", "append", "rewrite", "unchanged"])
def test_other_task_preserves_all_recommendations(tmp_path: Path, change: str) -> None:
    _with_first_recommendation(tmp_path)
    _stage(tmp_path, "")
    _journal(tmp_path, _OLD + _NEW.replace("3 | `GIT-004", "4 | `RECO-001") + _NEW)
    if change == "unchanged":
        assert validate_staged(tmp_path, _MESSAGE) == "GIT-004"
        return
    if change == "delete":
        _git(tmp_path, "rm", "--cached", _RECOMMENDATIONS)
    else:
        _stage_history(tmp_path, _FIRST + _CORRECTION if change == "append" else "new")
    with pytest.raises(ValueError, match="recommendations"):
        validate_staged(tmp_path, _MESSAGE)
