"""Read-only checks linking a Git message and its own roadmap snapshot."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

_TASK = r"[A-Z][A-Z0-9]*(?:-[A-Z][A-Z0-9]*)*-[0-9]+"
_SUBJECT = re.compile(
    rf"(?:feat|fix|refactor|data|docs|test|perf|ci|build|chore)\(({_TASK})\): \S.*"
)
_TRAILER = re.compile(r"^\s*Roadmap-Task\s*:", re.IGNORECASE | re.MULTILINE)
_MASTER = "## 2. Priorités actives"
_JOURNAL = "docs/activity.md"
_CLOSED = "## Tâches terminées"
_RECOMMENDATIONS = "docs/research/recommendations.md"
_FIELDS = (
    "Diffusion",
    "Signal",
    "Statut",
    "Filiation",
    "Motif",
    "Méthode",
    "Cible",
    "Sources",
    "Empreinte",
    "Limites",
)


@dataclass(frozen=True, slots=True)
class _Register:
    tasks: frozenset[str]
    done: frozenset[str]
    split: bool
    recommendations: str | None


def _git(root: Path, *args: str, stdin: str | None = None) -> str:
    """Keep Git's selected index and original blob line endings for prefix comparisons."""
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        input=stdin.encode("utf-8") if stdin is not None else None,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        reason = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"git {args[0]}: {reason or 'échec du contrôle'}")
    return result.stdout.decode("utf-8")


def _message_task(root: Path, message: str) -> str:
    subject = message.partition("\n")[0]
    match = _SUBJECT.fullmatch(subject)
    if not match or subject.endswith("."):
        raise ValueError("Format du sujet attendu : type(TASK-ID): résumé impératif")
    task = match.group(1)
    parsed = _git(root, "interpret-trailers", "--parse", stdin=message)
    fields = [line for line in parsed.splitlines() if _TRAILER.match(line)]
    if len(_TRAILER.findall(message)) != 1 or fields != [f"Roadmap-Task: {task}"]:
        raise ValueError(f"Un seul champ 'Roadmap-Task: {task}' attendu dans le bloc final Git.")
    return task


def _master_rows(markdown: str, heading: str) -> list[str]:
    """Keep the header even when there are no open tasks left."""
    lines = markdown.splitlines()
    if lines.count(heading) != 1:
        raise ValueError(f"ROADMAP.md / {_JOURNAL} : section unique attendue « {heading} ».")
    section = lines[lines.index(heading) + 1 :]
    rows = []
    for line in section:
        if line.startswith("|"):
            rows.append(line)
        elif rows or line.startswith("#"):
            break
    if len(rows) < 2 or "TASK-ID" not in rows[0] or "Statut" not in rows[0]:
        raise ValueError(f"ROADMAP.md / {_JOURNAL} : tableau invalide sous « {heading} ».")
    return rows[2:]


def _table(root: Path, revision: str, path: str, heading: str) -> dict[str, str]:
    markdown = _git(root, "cat-file", "blob", f"{revision}:{path}")
    statuses = {}
    for row in _master_rows(markdown, heading):
        cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", row.strip().strip("|"))]
        if len(cells) != 5 or not cells[0].isdigit() or not re.fullmatch(rf"`{_TASK}`", cells[1]):
            raise ValueError(f"{path} : ligne de tâche invalide : {row[:90]}")
        task = cells[1][1:-1]
        if task in statuses:
            raise ValueError(f"{path} : identifiant en double : {task}.")
        statuses[task] = cells[-1]
    return statuses


def _register(root: Path, revision: str) -> _Register:
    """Resolve both tables from the same commit, or both from the actual Git index."""
    roadmap = _table(root, revision, "ROADMAP.md", _MASTER)
    listing = ("ls-tree", "--name-only", revision) if revision else ("ls-files", "--cached")
    paths = _git(root, *listing, "--", _JOURNAL, _RECOMMENDATIONS).splitlines()
    history = None
    if _RECOMMENDATIONS in paths:
        history = _git(root, "cat-file", "blob", f"{revision}:{_RECOMMENDATIONS}")
    if _JOURNAL not in paths:
        done = frozenset(task for task, status in roadmap.items() if status == "fait")
        return _Register(frozenset(roadmap), done, False, history)
    journal = _table(root, revision, _JOURNAL, _CLOSED)
    overlap = roadmap.keys() & journal.keys()
    if overlap:
        raise ValueError(f"ROADMAP.md et {_JOURNAL} : doublons {sorted(overlap)}.")
    if not set(roadmap.values()) <= {"à faire", "en cours", "bloqué", "prêt à committer"}:
        raise ValueError("ROADMAP.md : seules les tâches ouvertes sont admises.")
    if set(journal.values()) != {"fait"}:
        raise ValueError(f"{_JOURNAL} doit contenir uniquement des tâches faites.")
    return _Register(frozenset(roadmap.keys() | journal.keys()), frozenset(journal), True, history)


def _check_record(entry: str, previous: str) -> None:
    """Check record structure and lineage without interpreting model weights."""
    pairs = re.findall(r"^- \*\*(\w+)\*\* (\S[^\n]*)$", entry, re.MULTILINE)
    if tuple(key for key, _ in pairs) != _FIELDS:
        raise ValueError(f"{_RECOMMENDATIONS} : champs attendus dans cet ordre : {_FIELDS}.")
    fields = dict(pairs)
    try:
        issued = date.fromisoformat(fields["Diffusion"])
    except ValueError as exc:
        raise ValueError(f"{_RECOMMENDATIONS} : date de diffusion invalide.") from exc
    if issued.isoformat() != fields["Diffusion"]:
        raise ValueError(f"{_RECOMMENDATIONS} : date de diffusion attendue au format AAAA-MM-JJ.")
    if not re.fullmatch(r"`[a-f0-9]{64}`", fields["Empreinte"]):
        raise ValueError(f"{_RECOMMENDATIONS} : empreinte SHA-256 attendue entre accents graves.")
    if not previous and fields["Filiation"] == "origine":
        return
    parent = re.fullmatch(
        r"(?:succède à|corrige|retire|confirme) (RECO-[0-9]+)", fields["Filiation"]
    )
    if not parent or f"## {parent.group(1)}" not in previous.splitlines():
        raise ValueError(f"{_RECOMMENDATIONS} : filiation vers une fiche antérieure requise.")


def _check_recommendations(task: str, before: str | None, after: str | None) -> None:
    """Allow one new section per RECO task. Published bytes are never editable."""
    if not re.fullmatch(r"RECO-[0-9]+", task):
        if before != after:
            raise ValueError(f"{_RECOMMENDATIONS} : ajout réservé à une tâche RECO.")
        return
    previous = before or ""
    if not after or not after.startswith(previous):
        raise ValueError(f"{_RECOMMENDATIONS} : historique supprimé ou réécrit.")
    addition = after[len(previous) :]
    heading = f"## {task}"
    if re.findall(r"^## .*$", addition, re.MULTILINE) != [heading]:
        raise ValueError(f"{_RECOMMENDATIONS} : une seule nouvelle fiche « {heading} » attendue.")
    if previous and not addition.startswith(f"\n{heading}\n"):
        raise ValueError(f"{_RECOMMENDATIONS} : ajout uniquement en fin de journal.")
    _check_record(addition.partition(heading)[2], previous)


def _check_transition(root: Path, message: str, parent: str, target: str) -> str:
    task = _message_task(root, message)
    before = _register(root, parent)
    after = _register(root, target)
    if before.split and not after.split:
        raise ValueError(f"Journal retiré : {_JOURNAL}.")
    if after.split and before.tasks - after.tasks:
        raise ValueError(f"ROADMAP.md : tâches perdues : {sorted(before.tasks - after.tasks)}.")
    previous, current = before.done, after.done
    if previous - current:
        raise ValueError(f"ROADMAP.md : tâches faites retirées : {sorted(previous - current)}.")
    if current - previous != {task}:
        raise ValueError(
            f"ROADMAP.md : seule {task} doit passer à fait. Transitions : {sorted(current - previous)}."
        )
    _check_recommendations(task, before.recommendations, after.recommendations)
    return task


def validate_staged(root: Path, message: str) -> str:
    """Validate HEAD against the index before Git creates a commit."""
    cleaned = _git(root, "stripspace", "--strip-comments", stdin=message)
    return _check_transition(root, cleaned, "HEAD", "")


def _resolve(root: Path, revision: str) -> str:
    return _git(root, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}").strip()


def validate_commit(root: Path, revision: str) -> str:
    """Check a recorded commit independently of the current files or index."""
    sha = _resolve(root, revision)
    message = _git(root, "log", "-1", "--format=%B", sha)
    return _check_transition(root, message, f"{sha}^", sha)


def validate_range(root: Path, base: str, tip: str) -> list[str]:
    """Check every introduced commit, excluding all ancestors of the previous tip."""
    end = _resolve(root, tip)
    if base == "0" * len(end):
        return [validate_commit(root, end)]
    start = _resolve(root, base)
    commits = _git(root, "rev-list", "--reverse", f"{start}..{end}").splitlines()
    if not commits:
        raise ValueError("Aucun nouveau commit dans la plage demandée.")
    tasks: list[str] = []
    for sha in commits:
        try:
            task = validate_commit(root, sha)
        except ValueError as exc:
            raise ValueError(f"{sha[:12]} : {exc}") from exc
        if task in tasks:
            raise ValueError(f"Plusieurs commits pour {task}.")
        tasks.append(task)
    return tasks


def _published_head(root: Path) -> str:
    if _git(root, "branch", "--show-current").strip() != "main":
        raise ValueError("Clôture attendue sur la branche main.")
    head = _resolve(root, "HEAD")
    tracking = _resolve(root, "refs/remotes/origin/main")
    remote = _git(root, "ls-remote", "--exit-code", "origin", "refs/heads/main").split()[0]
    if not head == tracking == remote:
        raise ValueError(
            f"Publication non confirmée. main={head}, origin/main={tracking}, serveur={remote}."
        )
    return head


def validate_handoff(root: Path, tasks: Sequence[str]) -> dict[str, str]:
    """Confirm a clean local tree and the actual published commits, without changing refs."""
    if not tasks or any(not re.fullmatch(_TASK, task) for task in tasks):
        raise ValueError("Fournir au moins un identifiant de tâche valide.")
    pending = _git(root, "status", "--porcelain", "--untracked-files=normal")
    if pending:
        raise ValueError(f"Fichiers locaux à examiner avant clôture :\n{pending.rstrip()}")
    head = _published_head(root)
    completed = _register(root, head).done
    confirmed = {}
    for task in tasks:
        if task not in completed:
            raise ValueError(f"{task} ne figure pas comme faite dans la roadmap publiée.")
        commits = _git(
            root,
            "log",
            "--format=%H",
            "--extended-regexp",
            f"--grep=^Roadmap-Task:[[:space:]]+{task}[[:space:]]*$",
            head,
        ).splitlines()
        if len(commits) != 1 or validate_commit(root, commits[0]) != task:
            raise ValueError(f"Commit unique introuvable pour {task}.")
        confirmed[task] = commits[0]
    return confirmed
