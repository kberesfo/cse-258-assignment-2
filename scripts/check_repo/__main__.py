"""Check a repo against the project output standard (repo-standard.md, v2).

Also validates portfolio.yml (the portfolio site contract) when present.

    python3 -I check_repo.py <path-to-repo> [--strict]

Checks the three input folders, results/, artifacts/, docs/, the Makefile's reports/clean
targets, the README's Results section, and privacy. Inputs are left to each project.
Standard library only. Reads the files git tracks. Exit 1 on any FAIL (--strict: or WARN).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

RESULTS_SUBDIRS = {"reports", "figures", "tables"}
RESULTS_TOP_FILES = {"metrics.json", "README.md", ".gitkeep"}
ROOT_PROSE_OK = {
    "README.md",
    "LICENSE",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "CITATION.cff",
}
NAME_OK = re.compile(r"^[a-z0-9][a-z0-9_.]*$")
MAX_BYTES = 5 * 1024 * 1024
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
EMAIL_OK = re.compile(r"noreply|example\.(com|org)|@v\d|git@github|\.(png|svg|jpg)$")
HOME_PATH = re.compile(r"(?:/Users/|/home/|C:\\\\Users\\\\)[A-Za-z0-9_.-]+")
HOME_OK = re.compile(r"/home/(user|vscode|runner|jovyan|codespace)\b")
LINK = re.compile(r"drive\.google\.com/file|youtu\.be/|youtube\.com/watch")
TEXT_EXT = {
    ".md",
    ".tex",
    ".py",
    ".ipynb",
    ".html",
    ".toml",
    ".txt",
    ".yml",
    ".yaml",
    ".json",
    ".bib",
    ".csv",
}
LEVELS = {"FAIL": 0, "WARN": 1, "PRIV": 2, "OK": 3}
PF_REQUIRED = ("title", "summary", "type", "tags")


def parse_manifest(text: str) -> dict[str, object]:
    """Parse the small YAML subset portfolio.yml uses: scalars, [a, b] and '- item' lists."""
    out: dict[str, object] = {}
    key = None
    for raw in text.splitlines():
        line = re.sub(r"\s+#.*$", "", raw).rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        item = re.match(r"^\s+-\s+(.+)$", line)
        if item and key:
            cur = out.setdefault(key, [])
            if isinstance(cur, list):
                cur.append(item.group(1).strip().strip("'\""))
            continue
        kv = re.match(r"^([A-Za-z_]+):\s*(.*)$", line)
        if not kv:
            continue
        key, val = kv.group(1), kv.group(2).strip()
        if val.startswith("[") and val.endswith("]"):
            out[key] = [v.strip().strip("'\"") for v in val[1:-1].split(",") if v.strip()]
        elif val:
            out[key] = val.strip("'\"")
        else:
            out[key] = []
    return out


def nb_has_outputs(path: Path) -> bool:
    import json

    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return any(c.get("outputs") for c in nb.get("cells", []))


def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    return r.stdout


def check(repo: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []

    def add(level: str, rule: str, msg: str) -> None:
        rows.append((level, rule, msg))

    files = [f for f in git(repo, "ls-files", "-z").split("\0") if f]
    fileset = set(files)

    # input folders
    for d in ("src", "scripts", "notebooks"):
        ok = any(f.startswith(d + "/") for f in files)
        add("OK" if ok else "FAIL", "I1", f"{d}/ present")

    # results/
    res = [f for f in files if f.startswith("results/")]
    if not res:
        add("FAIL", "O1", "no results/ folder (or nothing committed in it)")
    seen: set[str] = set()
    for f in res:
        parts = f.split("/")
        if len(parts) == 2:
            if parts[1] not in RESULTS_TOP_FILES:
                add("WARN", "O1", f"file at results/ top level: {f}")
        elif parts[1] not in RESULTS_SUBDIRS and parts[1] not in seen:
            seen.add(parts[1])
            hint = (
                "tables/"
                if parts[1] in {"summaries", "csv"}
                else "under reports/, figures/ or tables/"
            )
            add("WARN", "O1", f"results/{parts[1]}/ should be {hint}")
        if not NAME_OK.match(parts[-1]) and not parts[-1].startswith("."):
            add("WARN", "O4", f"not snake_case: {f}")
        size = (repo / f).stat().st_size if (repo / f).is_file() else 0
        if parts[1] in {"tables", "summaries"} and f.endswith(".csv") and size > 100_000:
            add(
                "WARN",
                "O7",
                f"{f} is {size // 1000} KB: row-level data? bin it or move to artifacts/",
            )
        if size > MAX_BYTES:
            add("WARN", "O5", f"over 5 MB: {f}")
    html = [f for f in files if f.endswith(".html")]
    if html:
        if "results/reports/index.html" in fileset:
            add("OK", "O3", "results/reports/index.html")
        else:
            add("WARN", "O3", "no results/reports/index.html")
        stray = [f for f in html if not f.startswith("results/reports/")]
        if stray:
            more = f" (+{len(stray) - 2} more)" if len(stray) > 2 else ""
            add(
                "WARN",
                "R1",
                f"{len(stray)} HTML file(s) outside results/reports/: {', '.join(stray[:2])}{more}",
            )
    elif res:
        add("WARN", "R1", "no notebook HTML reports committed")
    for top, dest in (
        ("figures", "results/figures/"),
        ("results_history", "artifacts/history/"),
        ("dist_history", "artifacts/history/"),
    ):
        if any(f.startswith(top + "/") for f in files):
            add("WARN", "O1", f"top-level {top}/ belongs in {dest}")

    # Makefile
    mk = repo / "Makefile"
    text = mk.read_text() if mk.is_file() else ""
    targets = set(re.findall(r"^([A-Za-z0-9_-]+)\s*:(?!=)", text, re.MULTILINE))
    for t, rule in (("reports", "M1"), ("clean", "M2")):
        add("OK" if t in targets else "FAIL", rule, f"make {t}")

    # docs/ and the root
    for f in files:
        if "/" in f or f in ROOT_PROSE_OK:
            continue
        if f.endswith((".md", ".tex", ".docx", ".pdf")):
            add("WARN", "D2", f"loose file at the root: {f} (move to docs/)")

    # .gitignore
    gi_path = repo / ".gitignore"
    gi = gi_path.read_text(errors="replace") if gi_path.is_file() else ""
    ignored = re.search(r"^/?artifacts/?$", gi, re.MULTILINE)
    add("OK" if ignored else "WARN", "G1", ".gitignore ignores artifacts/")
    if any(f.startswith("artifacts/") for f in files):
        add("FAIL", "G1", "files under artifacts/ are tracked")

    # README
    readme = repo / "README.md"
    body = readme.read_text(errors="replace") if readme.is_file() else ""
    heads = re.findall(r"^#{1,3}\s+(.+)$", body, re.MULTILINE)
    has = any("result" in h.lower() for h in heads)
    add("OK" if has else "WARN", "RM1", "README has a Results section")

    # portfolio.yml
    man_path = repo / "portfolio.yml"
    if man_path.is_file():
        man = parse_manifest(man_path.read_text(errors="replace"))
        for k in PF_REQUIRED:
            if not man.get(k):
                add("FAIL", "PF0", f"portfolio.yml: missing {k}")
        if man.get("type") not in {None, "graduate", "personal"}:
            add("FAIL", "PF0", "portfolio.yml: type must be graduate or personal")
        listed: list[tuple[str, str]] = []
        for k in ("docs", "notebooks", "code"):
            v = man.get(k) or []
            listed += [(k, x) for x in (v if isinstance(v, list) else [v])]
        if man.get("report"):
            listed.append(("report", str(man["report"])))
        for kind, path in listed:
            if path.startswith("/") or ".." in path.split("/") or "\\" in path:
                add("FAIL", "PF1", f"portfolio.yml: bad path {path}")
            elif path not in fileset:
                add("FAIL", "PF1", f"portfolio.yml: {path} is not tracked")
            elif kind == "docs" and not (path.startswith("docs/") and path.endswith(".md")):
                add("WARN", "PF1", f"portfolio.yml: docs entry not docs/*.md: {path}")
            elif kind == "notebooks" and not nb_has_outputs(repo / path):
                add("FAIL", "PF2", f"portfolio.yml: {path} has no stored outputs")
            elif kind == "report" and not re.fullmatch(r"docs/paper/([^/]+)/\1\.pdf", path):
                add(
                    "WARN",
                    "PF3",
                    "portfolio.yml: report not at docs/paper/<doc>/<doc>.pdf",
                )
        if not any(r[1].startswith("PF") for r in rows):
            add("OK", "PF", f"portfolio.yml: {len(listed)} listed path(s) valid")
    else:
        add("WARN", "PF", "no portfolio.yml (repo won't appear on the portfolio site)")

    # privacy
    for f in files:
        p = repo / f
        if p.suffix.lower() not in TEXT_EXT or not p.is_file():
            continue
        content = p.read_text(encoding="utf-8", errors="ignore")
        emails = {e for e in EMAIL.findall(content) if not EMAIL_OK.search(e)}
        if emails:
            add("PRIV", "P1", f"{f}: email(s) {', '.join(sorted(emails)[:5])}")
        homes = {h for h in HOME_PATH.findall(content) if not HOME_OK.match(h)}
        if homes:
            add("PRIV", "P2", f"{f}: local path(s) {', '.join(sorted(homes)[:3])}")
        if LINK.search(content) and not f.startswith("tests/"):
            add("PRIV", "P3", f"{f}: personal Drive/YouTube link")
    log = git(repo, "log", "--format=%ae").split()
    authors = sorted({a for a in log if "noreply" not in a})
    if authors:
        add("PRIV", "P4", f"commit author emails in history: {', '.join(authors)}")
    return rows


def main(argv: list[str]) -> int:
    if not argv or argv[0] in {"-h", "--help"}:
        print(__doc__)
        return 2
    repo = Path(argv[0]).resolve()
    rows = sorted(check(repo), key=lambda r: (LEVELS[r[0]], r[1]))
    print(f"# {repo.name}\n")
    for level, rule, msg in rows:
        print(f"{level:4}  {rule:<4} {msg}")
    n = {k: sum(r[0] == k for r in rows) for k in LEVELS}
    print(f"\n{n['FAIL']} fail, {n['WARN']} warn, {n['PRIV']} privacy, {n['OK']} ok")
    bad = {"FAIL", "WARN"} if "--strict" in argv else {"FAIL"}
    return 1 if any(r[0] in bad for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
