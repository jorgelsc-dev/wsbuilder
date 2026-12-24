#!/usr/bin/env python3
"""Calcula la siguiente versión de wsbuilder y fija la versión del paquete.

Lo usa .github/workflows/release.yml; solo usa la biblioteca estándar.

    release_plan.py plan --notes NOTAS.md     imprime clave=valor (GITHUB_OUTPUT)
    release_plan.py set-version X.Y.Z         escribe la versión en Cargo.toml y Cargo.lock

Reglas (Conventional Commits en el título de cada PR fusionado por squash):

- Solo cuentan los commits que cambian lo que se distribuye (DIST_PATHS).
- Cambio incompatible (`tipo!:` o `BREAKING CHANGE` en el cuerpo): menor
  mientras la versión sea 0.x, mayor desde la 1.0.
- `feat`: menor. Cualquier otro tipo: parche.
- Se aplica el nivel más alto de los commits acumulados desde el último tag.
- Sin tags, la primera versión es la de Cargo.toml. Si Cargo.toml lleva una
  versión mayor que la calculada (por ejemplo, 1.0.0), se usa esa.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

DIST_PATHS = ("src/", "examples/", "Cargo.toml", "Cargo.lock", "README.md", "README.en.md", "README.pt.md", "LICENSE")
TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
SUBJECT_RE = re.compile(r"^(?P<type>[a-z]+)(?:\((?P<scope>[^)]*)\))?(?P<bang>!)?: (?P<desc>.+)$")
SECTIONS = (
    ("breaking", "Cambios incompatibles"),
    ("feat", "Añadido"),
    ("fix", "Corregido"),
    ("perf", "Rendimiento"),
    ("other", "Otros cambios"),
)
PATCH, MINOR, MAJOR = 1, 2, 3


def git(*args: str) -> str:
    return subprocess.run(("git", *args), check=True, capture_output=True, text=True).stdout


def parse_version(text: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", text.strip())
    if not match:
        raise SystemExit(f"versión no válida: {text!r}")
    return tuple(int(part) for part in match.groups())  # type: ignore[return-value]


def cargo_version(root: Path) -> tuple[int, int, int]:
    in_package = False
    for line in (root / "Cargo.toml").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_package = stripped == "[package]"
        elif in_package and stripped.startswith("version"):
            return parse_version(stripped.split("=", 1)[1].strip().strip('"'))
    raise SystemExit("Cargo.toml no tiene [package] version")


def last_tag() -> tuple[str, tuple[int, int, int]] | None:
    best = None
    for tag in git("tag", "--merged", "HEAD", "--list", "v*").split():
        match = TAG_RE.match(tag)
        if match:
            version = tuple(int(part) for part in match.groups())
            if best is None or version > best[1]:
                best = (tag, version)
    return best  # type: ignore[return-value]


def commits_since(tag: str | None) -> list[dict]:
    rev = f"{tag}..HEAD" if tag else "HEAD"
    raw = git("log", "--no-merges", "--format=%H%x1f%s%x1f%b%x1e", rev)
    commits = []
    for record in raw.split("\x1e"):
        record = record.strip("\n")
        if not record:
            continue
        sha, subject, body = record.split("\x1f", 2)
        files = git("diff-tree", "--no-commit-id", "--name-only", "-r", "--root", sha).split()
        if not any(f == p or f.startswith(p) for f in files for p in DIST_PATHS):
            continue
        match = SUBJECT_RE.match(subject)
        kind = match.group("type") if match else "other"
        breaking = bool(match and match.group("bang")) or "BREAKING CHANGE" in body
        level = MAJOR if breaking else MINOR if kind == "feat" else PATCH
        section = "breaking" if breaking else kind if kind in ("feat", "fix", "perf") else "other"
        commits.append({"sha": sha, "subject": subject, "level": level, "section": section})
    return commits


def bump(version: tuple[int, int, int], level: int) -> tuple[int, int, int]:
    major, minor, patch = version
    if level == MAJOR and major == 0:
        level = MINOR  # 0.x: un cambio incompatible sube la versión menor
    if level == MAJOR:
        return (major + 1, 0, 0)
    if level == MINOR:
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def changelog_section(root: Path, version: str) -> str:
    text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    lines, inside = [], False
    for line in text.splitlines():
        if line.startswith("## ["):
            if inside:
                break
            inside = line.startswith(f"## [{version}]")
            continue
        if inside and not re.match(r"^\[[^\]]+\]: ", line):
            lines.append(line)
    return "\n".join(lines).strip()


def render_notes(commits: list[dict], repo: str) -> str:
    out = []
    for key, title in SECTIONS:
        items = [c for c in commits if c["section"] == key]
        if items:
            out.append(f"### {title}\n")
            for commit in items:
                link = f"https://github.com/{repo}/commit/{commit['sha']}" if repo else ""
                suffix = f" ([{commit['sha'][:7]}]({link}))" if link else f" ({commit['sha'][:7]})"
                out.append(f"- {commit['subject']}{suffix}")
            out.append("")
    return "\n".join(out).strip()


def plan(args: argparse.Namespace) -> int:
    root = Path(args.root)
    base = cargo_version(root)
    tag = last_tag()
    if tag is None:
        version = base
        notes = changelog_section(root, "%d.%d.%d" % version)
        release = True
        previous = ""
    else:
        previous, current = tag
        commits = commits_since(previous)
        release = bool(commits)
        version = bump(current, max((c["level"] for c in commits), default=PATCH))
        if base > version:
            version = base
        notes = render_notes(commits, args.repo)
        if release:
            notes += f"\n\n**Cambios**: https://github.com/{args.repo}/compare/{previous}...v%d.%d.%d" % version
    text = "%d.%d.%d" % version
    Path(args.notes).write_text((notes or "Sin cambios.") + "\n", encoding="utf-8")
    print(f"version={text}")
    print(f"tag=v{text}")
    print(f"previous={previous}")
    print(f"release={'true' if release else 'false'}")
    return 0


def set_version(args: argparse.Namespace) -> int:
    root = Path(args.root)
    version = "%d.%d.%d" % parse_version(args.version)
    for name, header in (("Cargo.toml", "[package]"), ("Cargo.lock", None)):
        path = root / name
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        in_block, done = False, False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if header is not None and stripped.startswith("["):
                in_block = stripped == header
            elif header is None and stripped == '[[package]]':
                in_block = False
            elif header is None and stripped == 'name = "wsbuilder"':
                in_block = True
            elif in_block and stripped.startswith("version") and not done:
                lines[i] = f'version = "{version}"\n'
                done = True
        if not done:
            raise SystemExit(f"no se encontró la versión del paquete en {name}")
        path.write_text("".join(lines), encoding="utf-8")
    print(f"versión {version} escrita en Cargo.toml y Cargo.lock")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".")
    sub = parser.add_subparsers(dest="command", required=True)
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--notes", required=True)
    p_plan.add_argument("--repo", default="")
    p_plan.set_defaults(func=plan)
    p_set = sub.add_parser("set-version")
    p_set.add_argument("version")
    p_set.set_defaults(func=set_version)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
