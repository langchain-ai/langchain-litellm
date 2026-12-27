"""Fail unless the built wheel and sdist hold the repository's files and nothing else.

A build runs third-party tools, and a bad one can change the package. The Release
workflow runs this between the build and the upload, in a job where none of those
tools ran, so it needs nothing outside the standard library. It reads the two
files and never unpacks or runs them.

hatchling writes METADATA, PKG-INFO, WHEEL and RECORD itself. Each of their lines
must follow from pyproject.toml, README.md or the wheel's own files, except the
two that name the metadata version and the hatchling version.

It sees the files that the index of the wheel lists. PyPI refuses a wheel that
holds others.
"""

import argparse
import base64
import hashlib
import re
import sys
import tarfile
import tomllib
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

PACKAGE = "langchain_litellm"
REMEDY = (
    "Nothing was uploaded. If a change in this repository or a new hatchling explains "
    "these lines, correct scripts/check_dist.py on main, then run the Release workflow "
    "by hand with the tag. If nothing explains them, a tool that the build job runs "
    "changed the package: do not publish before you know which one."
)


def _project(source: Path) -> dict[str, Any]:
    text = (source / "pyproject.toml").read_text(encoding="utf-8")
    project: dict[str, Any] = tomllib.loads(text)["project"]
    return project


def _package(source: Path) -> dict[str, bytes]:
    """The package's files, without the .pyc files Python writes next to them."""
    return {
        path.relative_to(source).as_posix(): path.read_bytes()
        for path in (source / PACKAGE).rglob("*")
        if path.is_file() and path.suffix != ".pyc"
    }


def _canonical(requirement: str) -> str:
    """One spelling per requirement: hatchling sorts the limits and spaces the marker.

    Only plain spaces go. A metadata parser ends the line at a carriage return, so
    removing one here would hide a name that it cuts in two.
    """
    limits, semicolon, marker = requirement.replace(" ", "").partition(";")
    name = re.split("[<>=!~]", limits, maxsplit=1)[0]
    ordered = ",".join(sorted(limits.removeprefix(name).split(",")))
    return name + ordered + semicolon + marker.replace('"', "'")


def _line_problems(text: str, expected: set[str], varying: str = "") -> list[str]:
    """The lines nothing explains and the ones left out, except any like `varying`."""
    lines = {line for line in text.split("\n") if not re.fullmatch(varying, line)}
    return [
        *(f"has the unexplained line {line!r}" for line in sorted(lines - expected)),
        *(f"lacks the line {line!r}" for line in sorted(expected - lines)),
    ]


def _metadata_problems(text: str, source: Path) -> list[str]:
    project = _project(source)
    expected = {
        f"Name: {project['name']}",
        f"Version: {project['version']}",
        f"Summary: {project['description']}",
        *(f"Project-URL: {label}, {url}" for label, url in project["urls"].items()),
        *(f"Author: {author['name']}" for author in project["authors"]),
        f"License: {project['license']['text']}",
        "License-File: LICENSE",
        *(f"Classifier: {classifier}" for classifier in project["classifiers"]),
        f"Requires-Python: {_canonical(project['requires-python'])}",
        *(f"Requires-Dist: {_canonical(entry)}" for entry in project["dependencies"]),
        "Description-Content-Type: text/markdown",
    }
    headers, _, body = text.partition("\n\n")
    headers = re.sub(
        "(?m)^(Requires-(?:Dist|Python): )(.*)$",
        lambda match: match[1] + _canonical(match[2]),
        headers,
    )
    found = _line_problems(headers, expected, r"Metadata-Version: \d\.\d")
    if body != (source / "README.md").read_text(encoding="utf-8"):
        found.append("does not end with README.md")
    return found


def _compare(
    files: Iterable[tuple[str, bytes | None]],
    original: Callable[[str], bytes | None],
    required: Iterable[str],
    generated: dict[str, Callable[[str], list[str]]],
) -> list[str]:
    """Look at every entry, not at every name: two entries can share one name."""
    found = []
    names = set()
    for name, data in files:
        names.add(name)
        if data is None:
            found.append(f"{name} is not a plain file")
        elif name in generated:
            text = data.decode(errors="replace")
            found += [f"{name} {problem}" for problem in generated[name](text)]
        elif (expected := original(name)) is None:
            found.append(f"{name} is not in the repository")
        elif data != expected:
            found.append(f"{name} differs from the repository")
    missing = {*required, *generated} - names
    return [*found, *(f"{name} is missing" for name in sorted(missing))]


def _wheel_problems(path: Path, source: Path) -> list[str]:
    info = path.name.removesuffix("-py3-none-any.whl") + ".dist-info"
    with zipfile.ZipFile(path) as wheel:
        files = [(entry.filename, wheel.read(entry)) for entry in wheel.infolist()]
    originals = _package(source)
    originals[f"{info}/licenses/LICENSE"] = (source / "LICENSE").read_bytes()
    rows = {f"{info}/RECORD,,"}
    for name, data in files:
        if name != f"{info}/RECORD":
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode()
            rows.add(f"{name},sha256={digest.rstrip('=')},{len(data)}")
    layout = {"Wheel-Version: 1.0", "Root-Is-Purelib: true", "Tag: py3-none-any"}
    return _compare(
        files,
        originals.get,
        originals,
        {
            f"{info}/METADATA": lambda text: _metadata_problems(text, source),
            f"{info}/RECORD": lambda text: _line_problems(text, rows),
            f"{info}/WHEEL": lambda text: _line_problems(
                text, layout, r"|Generator: hatchling [\d.]+"
            ),
        },
    )


def _sdist_problems(path: Path, source: Path) -> list[str]:
    top = path.name.removesuffix(".tar.gz") + "/"
    files = []
    # Without ignore_zeros, a damaged block ends the list, and tar unpacks what follows.
    with tarfile.open(path, "r:gz", ignore_zeros=True) as sdist:
        for member in sdist:
            content = sdist.extractfile(member) if member.isreg() else None
            files.append((member.name, content.read() if content else None))

    def original(name: str) -> bytes | None:
        file = (source / name.removeprefix(top)).resolve()
        inside = name.startswith(top) and file.is_relative_to(source.resolve())
        return file.read_bytes() if inside and file.is_file() else None

    return _compare(
        files,
        original,
        (top + name for name in _package(source)),
        {f"{top}PKG-INFO": lambda text: _metadata_problems(text, source)},
    )


def problems(dist: Path, source: Path) -> list[str]:
    """Each way the files in `dist` differ from the checkout in `source`."""
    release = f"{PACKAGE}-{_project(source)['version']}"
    checks = {
        f"{release}-py3-none-any.whl": _wheel_problems,
        f"{release}.tar.gz": _sdist_problems,
    }
    # `uv build` leaves a .gitignore there.
    built = {path.name for path in dist.iterdir()} - {".gitignore"}
    if built != set(checks):
        return [
            *(
                f"{name} is not a file of this release"
                for name in sorted(built - set(checks))
            ),
            *(f"{name} is missing" for name in sorted(set(checks) - built)),
        ]
    return [
        f"{name}: {problem}"
        for name, check in checks.items()
        for problem in check(dist / name, source)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, help="the folder with the wheel and sdist")
    parser.add_argument("source", type=Path, help="the checkout they were built from")
    args = parser.parse_args(argv)
    found = problems(args.dist, args.source)
    for problem in found:
        print(problem, file=sys.stderr)
    if found:
        print(REMEDY, file=sys.stderr)
        return 1
    print(f"The wheel and the sdist in {args.dist} match the repository")
    return 0


if __name__ == "__main__":
    sys.exit(main())
