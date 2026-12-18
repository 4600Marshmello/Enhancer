set -eu

python3 - <<'PY'
import ast
import subprocess
import urllib.request

from pathlib import Path


destination = Path("core/legacy_detail_engine.py")

if not Path("core/detail_engine.py").is_file():
    raise SystemExit(
        "Run this command from the Enhancer repository root."
    )


def valid_legacy_source(source):
    if not source:
        return False

    if "from core.legacy_detail_engine import" in source:
        return False

    if "class DetailEngine" not in source:
        return False

    if "def _dimensions(" not in source:
        return False

    if "def _run_super_resolution(" not in source:
        return False

    if "def get_engine(" not in source:
        return False

    if "def output_suffix(" not in source:
        return False

    try:
        ast.parse(source)

    except SyntaxError:
        return False

    return True


if destination.is_file():
    existing = destination.read_text(
        encoding="utf-8"
    )

    if valid_legacy_source(existing):
        print(
            "Existing legacy dispatcher is valid."
        )

        raise SystemExit(0)


source = None
source_name = None

try:
    history = subprocess.check_output(
        [
            "git",
            "log",
            "--format=%H",
            "--",
            "core/detail_engine.py",
        ],
        text=True,
        stderr=subprocess.DEVNULL,
    ).splitlines()

except (
    subprocess.CalledProcessError,
    FileNotFoundError,
):
    history = []


for commit in history:
    try:
        candidate = subprocess.check_output(
            [
                "git",
                "show",
                f"{commit}:core/detail_engine.py",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )

    except subprocess.CalledProcessError:
        continue

    if valid_legacy_source(candidate):
        source = candidate
        source_name = f"Git commit {commit}"

        break


if source is None:
    url = (
        "https://raw.githubusercontent.com/"
        "4600Marshmello/Enhancer/main/"
        "core/detail_engine.py"
    )

    try:
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Enhancer-Dispatcher-Recovery"
            },
        )

        with urllib.request.urlopen(
            request,
            timeout=30,
        ) as response:
            candidate = response.read().decode(
                "utf-8"
            )

        if valid_legacy_source(candidate):
            source = candidate

            source_name = (
                "Original GitHub dispatcher"
            )

    except Exception as exc:
        print(
            f"Remote recovery unavailable: {exc}"
        )


if source is None:
    raise SystemExit(
        "Could not locate the original dispatcher. "
        "Fetch the complete Git history using "
        "'git fetch --unshallow' if this is a shallow clone, "
        "then run this command again."
    )


temporary = destination.with_suffix(
    ".py.tmp"
)

temporary.write_text(
    source,
    encoding="utf-8",
)

compile(
    source,
    str(destination),
    "exec",
)

temporary.replace(destination)

print()
print("SUCCESS: Legacy dispatcher restored.")
print("Source:", source_name)
print("File:", destination)
print("Size:", destination.stat().st_size, "bytes")
print("Lines:", len(source.splitlines()))
print("Syntax verification passed.")
PY
