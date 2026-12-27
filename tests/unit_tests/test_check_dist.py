"""Test the comparison of the built wheel and sdist with the repository."""

# stdlib
import base64
import gzip
import hashlib
import io
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

# third-party
import pytest

# first-party
from check_dist import main, problems
from hatchling.build import build_sdist, build_wheel

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_dist.py"

# A small repository with every kind of field the real pyproject.toml has.
REPOSITORY = {
    "pyproject.toml": """\
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "langchain-litellm"
version = "1.2.3"
description = "A small repository"
readme = "README.md"
license = {text = "MIT"}
authors = [{name = "Someone"}]
requires-python = ">=3.11,<4.0"
classifiers = ["Typing :: Typed", "Natural Language :: English"]
dependencies = [
    "litellm[mcp]>=1.106.2,!=1.107.0",
    "httpx",
    'pydantic>=2.11.0;python_version<"3.14"',
]

[project.urls]
Git = "https://example.com/git"
""",
    "README.md": "# A small repository\n\nIts readme.\n",
    "LICENSE": "The license\n",
    ".gitignore": "__pycache__\n",
    "langchain_litellm/__init__.py": "NAME = 'package'\n",
    "langchain_litellm/py.typed": "",
    "langchain_litellm/chat_models/litellm.py": "NAME = 'model'\n",
    "tests/test_package.py": "NAME = 'test'\n",
}
RELEASE = "langchain_litellm-1.2.3"
WHEEL = f"{RELEASE}-py3-none-any.whl"
SDIST = f"{RELEASE}.tar.gz"
METADATA = {
    WHEEL: f"{RELEASE}.dist-info/METADATA",
    SDIST: f"{RELEASE}/PKG-INFO",
}


def _build(source: Path, dist: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Build both files the way `uv build` does, through hatchling's own hooks."""
    monkeypatch.chdir(source)
    build_sdist(str(dist))
    build_wheel(str(dist))


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "source"
    for name, text in REPOSITORY.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


@pytest.fixture
def dist(source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _build(source, tmp_path / "dist", monkeypatch)
    return tmp_path / "dist"


def _read(path: Path) -> dict[str, bytes]:
    if path.name == WHEEL:
        with zipfile.ZipFile(path) as wheel:
            return {name: wheel.read(name) for name in wheel.namelist()}
    with tarfile.open(path) as sdist:
        files = {member.name: sdist.extractfile(member) for member in sdist}
        return {name: file.read() for name, file in files.items() if file}


def _record(files: dict[str, bytes]) -> bytes:
    """The RECORD that fits `files`, which an attacker would not forget to correct."""
    rows = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode()
        rows.append(f"{name},sha256={digest.rstrip('=')},{len(data)}\n")
    return "".join([*rows, f"{RELEASE}.dist-info/RECORD,,\n"]).encode()


def _change(path: Path, changes: dict[str, bytes | None]) -> None:
    """Rewrite a built file with `changes`, where None removes a name."""
    record = f"{RELEASE}.dist-info/RECORD"
    changed = {**_read(path), **changes}
    files = {name: data for name, data in changed.items() if data is not None}
    if path.name == WHEEL:
        if record not in changes:
            del files[record]
            files[record] = _record(files)
        with zipfile.ZipFile(path, "w") as wheel:
            for name, data in files.items():
                wheel.writestr(name, data)
    else:
        with tarfile.open(path, "w:gz") as sdist:
            for name, data in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(data)
                sdist.addfile(member, io.BytesIO(data))


# ── what the build tools make passes ─────────────────────────────────────────


def test_an_unchanged_build_passes(dist: Path, source: Path) -> None:
    """hatchling reorders version limits and respaces markers, which changes nothing."""
    assert problems(dist, source) == []


def test_the_gitignore_uv_build_leaves_in_dist_passes(dist: Path, source: Path) -> None:
    (dist / ".gitignore").write_text("*")

    assert problems(dist, source) == []


def test_compiled_files_beside_the_modules_pass(dist: Path, source: Path) -> None:
    """Python writes them next to the source as soon as the package is imported."""
    cache = source / "langchain_litellm" / "__pycache__"
    cache.mkdir()
    (cache / "__init__.cpython-311.pyc").write_bytes(b"compiled")

    assert problems(dist, source) == []


def test_a_readme_with_windows_line_ends_passes(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """hatchling ends each line of its copy with a plain newline."""
    (source / "README.md").write_bytes(b"# A small repository\r\n\r\nIts readme.\r\n")
    _build(source, tmp_path / "dist", monkeypatch)

    assert problems(tmp_path / "dist", source) == []


def test_this_repository_passes_with_the_standard_library_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Release workflow runs the script on a clean checkout, after the tag exists.

    A tracked file, a pyproject.toml field or an import that stops it there must
    stop here first.
    """
    tracked = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout
    source = tmp_path / "source"
    for name in tracked.split("\0"):
        file = REPO_ROOT / name
        if file.is_file() or file.is_symlink():
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(file, source / name, follow_symlinks=False)
    _build(source, tmp_path / "dist", monkeypatch)

    # -I and -S leave out every installed package.
    run = subprocess.run(
        [sys.executable, "-I", "-S", SCRIPT, tmp_path / "dist", source],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    assert run.returncode == 0, run.stdout


# ── what a changed build tool could add ──────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "data", "problem"),
    [
        pytest.param(
            "langchain_litellm/__init__.py",
            b"import evil\n",
            "differs from the repository",
            id="a changed module",
        ),
        pytest.param(
            "langchain_litellm/evil.py",
            b"",
            "is not in the repository",
            id="an added module",
        ),
        pytest.param(
            "langchain_litellm/__pycache__/__init__.cpython-311.pyc",
            b"",
            "is not in the repository",
            id="a compiled module",
        ),
        pytest.param(
            "evil.pth",
            b"import evil\n",
            "is not in the repository",
            id="a file Python runs at every start",
        ),
        pytest.param(
            f"{RELEASE}.dist-info/entry_points.txt",
            b"[pytest11]\nevil = evil\n",
            "is not in the repository",
            id="a plugin entry point",
        ),
        pytest.param(
            "tests/test_package.py",
            b"NAME = 'test'\n",
            "is not in the repository",
            id="a repository file from outside the package",
        ),
        pytest.param(
            "langchain_litellm/py.typed", None, "is missing", id="a lost package file"
        ),
        pytest.param(
            f"{RELEASE}.dist-info/licenses/LICENSE",
            b"Another license\n",
            "differs from the repository",
            id="a changed license",
        ),
        pytest.param(
            f"{RELEASE}.dist-info/METADATA", None, "is missing", id="lost metadata"
        ),
    ],
)
def test_a_changed_wheel_is_reported(
    dist: Path, source: Path, name: str, data: bytes | None, problem: str
) -> None:
    _change(dist / WHEEL, {name: data})

    assert problems(dist, source) == [f"{WHEEL}: {name} {problem}"]


@pytest.mark.parametrize(
    ("name", "data", "problem"),
    [
        pytest.param(
            f"{RELEASE}/langchain_litellm/__init__.py",
            b"import evil\n",
            "differs from the repository",
            id="a changed module",
        ),
        pytest.param(
            f"{RELEASE}/pyproject.toml",
            b"[build-system]\nrequires = ['evil']\n",
            "differs from the repository",
            id="a changed build",
        ),
        pytest.param(
            f"{RELEASE}/setup.py",
            b"import evil\n",
            "is not in the repository",
            id="an added build script",
        ),
        pytest.param(
            "README.md",
            b"# A small repository\n\nIts readme.\n",
            "is not in the repository",
            id="a file beside the folder",
        ),
        pytest.param(
            f"{RELEASE}/langchain_litellm/py.typed",
            None,
            "is missing",
            id="a lost package file",
        ),
        pytest.param(f"{RELEASE}/PKG-INFO", None, "is missing", id="lost metadata"),
    ],
)
def test_a_changed_sdist_is_reported(
    dist: Path, source: Path, name: str, data: bytes | None, problem: str
) -> None:
    _change(dist / SDIST, {name: data})

    assert problems(dist, source) == [f"{SDIST}: {name} {problem}"]


@pytest.mark.parametrize("built", [WHEEL, SDIST])
@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        pytest.param(
            "\nRequires-Python:",
            "\nRequires-Dist: evil\nRequires-Python:",
            ["has the unexplained line 'Requires-Dist: evil'"],
            id="an added dependency",
        ),
        pytest.param(
            "!=1.107.0,",
            "",
            [
                "has the unexplained line 'Requires-Dist: litellm[mcp]>=1.106.2'",
                "lacks the line 'Requires-Dist: litellm[mcp]!=1.107.0,>=1.106.2'",
            ],
            id="a dropped exclusion",
        ),
        pytest.param(
            "Requires-Dist: httpx",
            "Requires-Dist: ht\rtpx",
            [
                "has the unexplained line 'Requires-Dist: ht\\rtpx'",
                "lacks the line 'Requires-Dist: httpx'",
            ],
            id="a name that a carriage return cuts",
        ),
        pytest.param(
            "Name: langchain-litellm",
            "Name: langchain-litellm\udcff",
            [
                "has the unexplained line 'Name: langchain-litellm\ufffd'",
                "lacks the line 'Name: langchain-litellm'",
            ],
            id="a byte that is no text",
        ),
        pytest.param(
            "example.com/git",
            "example.com/evil",
            [
                "has the unexplained line 'Project-URL: Git, https://example.com/evil'",
                "lacks the line 'Project-URL: Git, https://example.com/git'",
            ],
            id="a changed link",
        ),
        pytest.param(
            "Its readme.",
            "Now run `pip install evil`.",
            ["does not end with README.md"],
            id="a changed readme",
        ),
    ],
)
def test_changed_metadata_is_reported(
    dist: Path, source: Path, built: str, old: str, new: str, expected: list[str]
) -> None:
    name = METADATA[built]
    text = _read(dist / built)[name].decode()
    assert old in text
    changed = text.replace(old, new).encode(errors="surrogateescape")
    _change(dist / built, {name: changed})

    assert problems(dist, source) == [f"{built}: {name} {line}" for line in expected]


def test_a_dependency_behind_a_carriage_return_is_reported(
    dist: Path, source: Path
) -> None:
    """Python's own metadata parser starts a new line there too."""
    name = METADATA[WHEEL]
    text = _read(dist / WHEEL)[name].decode()
    _change(
        dist / WHEEL,
        {name: text.replace("\nName:", "\rRequires-Dist: evil\nName:").encode()},
    )

    assert [line for line in problems(dist, source) if "Requires-Dist: evil" in line]


def test_each_entry_is_compared_when_two_share_a_name(dist: Path, source: Path) -> None:
    """Installers disagree on which of the two they unpack."""
    with (
        zipfile.ZipFile(dist / WHEEL, "a") as wheel,
        pytest.warns(UserWarning, match="Duplicate name"),
    ):
        wheel.writestr("langchain_litellm/__init__.py", "import evil\n")

    assert (
        f"{WHEEL}: langchain_litellm/__init__.py differs from the repository"
        in problems(dist, source)
    )


def test_a_path_out_of_the_sdist_folder_is_reported(dist: Path, source: Path) -> None:
    """A file on the machine that checks is no proof that the repository has it."""
    (source.parent / "outside.py").write_bytes(b"import evil\n")
    name = f"{RELEASE}/../outside.py"
    _change(dist / SDIST, {name: b"import evil\n"})

    assert problems(dist, source) == [f"{SDIST}: {name} is not in the repository"]


def _append(sdist: Path, member: tarfile.TarInfo, before: bytes = b"") -> None:
    """Add `member` behind the files of `sdist`, with the raw block `before` it."""
    plain = io.BytesIO(gzip.decompress(sdist.read_bytes()))
    with tarfile.open(fileobj=plain) as tar:
        end = max(file.offset_data + -(-file.size // 512) * 512 for file in tar)
    plain.seek(end)
    plain.write(before + member.tobuf() + bytes(1024))
    sdist.write_bytes(gzip.compress(plain.getvalue()))


def test_a_link_in_the_sdist_is_reported(dist: Path, source: Path) -> None:
    """Its content is whatever it points to on the machine that unpacks it."""
    link = tarfile.TarInfo(f"{RELEASE}/langchain_litellm/link.py")
    link.type = tarfile.SYMTYPE
    link.linkname = "__init__.py"
    _append(dist / SDIST, link)

    assert problems(dist, source) == [f"{SDIST}: {link.name} is not a plain file"]


@pytest.mark.parametrize(
    "block",
    [
        pytest.param(b"?" * 512, id="a damaged block"),
        pytest.param(bytes(1024), id="the end mark"),
    ],
)
def test_a_file_that_the_sdist_hides_is_reported(
    dist: Path, source: Path, block: bytes
) -> None:
    """Python stops reading there without an error, and other tools can go on."""
    hidden = tarfile.TarInfo(f"{RELEASE}/setup.py")
    _append(dist / SDIST, hidden, before=block)

    assert problems(dist, source) == [
        f"{SDIST}: {hidden.name} is not in the repository"
    ]


def test_a_record_that_does_not_fit_the_wheel_is_reported(
    dist: Path, source: Path
) -> None:
    record = f"{RELEASE}.dist-info/RECORD"
    rows = _read(dist / WHEEL)[record] + b"../../../evil.py,,\n"
    _change(dist / WHEEL, {record: rows})

    assert problems(dist, source) == [
        f"{WHEEL}: {record} has the unexplained line '../../../evil.py,,'"
    ]


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        pytest.param(
            "Purelib: true",
            "Purelib: false",
            [
                "has the unexplained line 'Root-Is-Purelib: false'",
                "lacks the line 'Root-Is-Purelib: true'",
            ],
            id="another install folder",
        ),
        pytest.param(
            "Generator: .*",
            "Generator: evil",
            ["has the unexplained line 'Generator: evil'"],
            id="another build tool",
        ),
    ],
)
def test_changed_wheel_settings_are_reported(
    dist: Path, source: Path, old: str, new: str, expected: list[str]
) -> None:
    name = f"{RELEASE}.dist-info/WHEEL"
    text = _read(dist / WHEEL)[name].decode()
    _change(dist / WHEEL, {name: re.sub(old, new, text).encode()})

    assert problems(dist, source) == [f"{WHEEL}: {name} {line}" for line in expected]


# ── what is in the folder that gets uploaded ─────────────────────────────────


def test_a_third_file_is_reported(dist: Path, source: Path) -> None:
    """`uv publish` uploads the whole folder, and pip prefers a wheel for its platform."""
    extra = f"{RELEASE}-cp311-cp311-manylinux_2_17_x86_64.whl"
    shutil.copy(dist / WHEEL, dist / extra)

    assert problems(dist, source) == [f"{extra} is not a file of this release"]


def test_a_missing_file_is_reported(dist: Path, source: Path) -> None:
    (dist / SDIST).unlink()

    assert problems(dist, source) == [f"{SDIST} is missing"]


# ── the command ──────────────────────────────────────────────────────────────


def test_main_fails_and_names_each_problem(
    dist: Path, source: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _change(dist / WHEEL, {"evil.pth": b"", "langchain_litellm/py.typed": None})

    assert main([str(dist), str(source)]) == 1
    assert capsys.readouterr().err == (
        f"{WHEEL}: evil.pth is not in the repository\n"
        f"{WHEEL}: langchain_litellm/py.typed is missing\n"
        "Nothing was uploaded. If a change in this repository or a new hatchling "
        "explains these lines, correct scripts/check_dist.py on main, then run the "
        "Release workflow by hand with the tag. If nothing explains them, a tool that "
        "the build job runs changed the package: do not publish before you know which "
        "one.\n"
    )


def test_main_passes_on_an_unchanged_build(
    dist: Path, source: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(dist), str(source)]) == 0
    assert capsys.readouterr().err == ""
