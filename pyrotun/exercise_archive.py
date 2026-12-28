"""Monthly tar.gz archiving of old exercise directories in ~/polar_dump.

Live exercises are directories named by start timestamp, containing a handful
of files each. To keep the file count down (rsnapshot), directories older than
a few months are packed into ``archive/YYYY-MM.tar.gz`` with members named
``<timestamp>/<file>``.
"""

import argparse
import datetime
import shutil
import tarfile
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pyrotun

logger = pyrotun.getLogger(__name__)

EXERCISE_DIR = Path.home() / "polar_dump"
ARCHIVE_NAME = "archive"
MONTH_LEN = len("YYYY-MM")


def is_exercise_name(name: str) -> bool:
    try:
        datetime.datetime.fromisoformat(name)
    except ValueError:
        return False
    return True


def is_archive_path(path: Path | str, exercise_dir: Path = EXERCISE_DIR) -> bool:
    """True for the archive directory itself or anything inside it"""
    p = Path(path)
    return (
        p == exercise_dir / ARCHIVE_NAME or (exercise_dir / ARCHIVE_NAME) in p.parents
    )


def live_exercises(exercise_dir: Path = EXERCISE_DIR) -> list[Path]:
    return sorted(
        p
        for p in exercise_dir.glob("20[23]*")
        if p.is_dir() and is_exercise_name(p.name)
    )


def archive_files(exercise_dir: Path = EXERCISE_DIR) -> list[Path]:
    return sorted((exercise_dir / ARCHIVE_NAME).glob("*.tar.gz"))


def iter_archived_files(
    filename: str, exercise_dir: Path = EXERCISE_DIR
) -> Iterator[tuple[str, bytes]]:
    """Yield (exercise name, content) for every archived file called `filename`.

    Reads each tarball in a single pass, sorted by exercise name per month."""
    for archive in archive_files(exercise_dir):
        found = []
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                parent, _, base = member.name.partition("/")
                if member.isfile() and base == filename:
                    fileobj = tar.extractfile(member)
                    assert fileobj is not None
                    found.append((parent, fileobj.read()))
        yield from sorted(found)


def archived_exercise_names(exercise_dir: Path = EXERCISE_DIR) -> list[str]:
    names = set()
    for archive in archive_files(exercise_dir):
        with tarfile.open(archive, "r:gz") as tar:
            names.update(
                m.name.split("/")[0] for m in tar if m.isfile() and "/" in m.name
            )
    return sorted(names)


@contextmanager
def extracted_month(month: str, exercise_dir: Path = EXERCISE_DIR) -> Iterator[Path]:
    """Extract an archived month ("YYYY-MM") to a temporary directory and
    yield it. Exercise directories are found as children of the yielded path.
    The extraction is removed on exit; nothing is written back."""
    archive = exercise_dir / ARCHIVE_NAME / f"{month}.tar.gz"
    with tempfile.TemporaryDirectory(prefix="polar_dump_") as tmp:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(tmp, filter="data")
        yield Path(tmp)


def _cutoff_month(months_to_keep: int, today: datetime.date) -> str:
    index = today.year * 12 + (today.month - 1) - (months_to_keep - 1)
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def _file_list(root_names: list[Path]) -> dict[str, int]:
    sizes = {}
    for directory in root_names:
        for f in directory.rglob("*"):
            if f.is_file():
                sizes[f"{directory.name}/{f.relative_to(directory)}"] = f.stat().st_size
    return sizes


def archive_month(
    month: str, directories: list[Path], exercise_dir: Path = EXERCISE_DIR
) -> Path:
    """Pack directories into archive/<month>.tar.gz (merging with an existing
    archive of the same month), verify it, and only then remove the directories."""
    archive_dir = exercise_dir / ARCHIVE_NAME
    archive_dir.mkdir(exist_ok=True)
    target = archive_dir / f"{month}.tar.gz"
    tmp_target = archive_dir / f"{month}.tar.gz.tmp"
    expected = _file_list(directories)

    with tarfile.open(tmp_target, "w:gz") as out:
        if target.exists():
            with tarfile.open(target, "r:gz") as old:
                for member in old:
                    if member.isfile() and member.name not in expected:
                        out.addfile(member, old.extractfile(member))
                        expected[member.name] = member.size
        for directory in directories:
            out.add(directory, arcname=directory.name)

    with tarfile.open(tmp_target, "r:gz") as check:
        actual = {m.name: m.size for m in check if m.isfile()}
    if actual != expected:
        tmp_target.unlink()
        raise RuntimeError(f"Verification of archive for {month} failed")

    tmp_target.replace(target)
    for directory in directories:
        shutil.rmtree(directory)
    logger.info(f"Archived {len(directories)} exercises to {target}")
    return target


def archive_old(
    months_to_keep: int = 2,
    exercise_dir: Path = EXERCISE_DIR,
    today: datetime.date | None = None,
) -> int:
    """Archive exercise directories from months older than the `months_to_keep`
    most recent (the current month counts as one). Returns number archived."""
    cutoff = _cutoff_month(months_to_keep, today or datetime.date.today())
    by_month: dict[str, list[Path]] = {}
    for directory in live_exercises(exercise_dir):
        month = directory.name[:MONTH_LEN]
        if month < cutoff:
            by_month.setdefault(month, []).append(directory)
    for month, directories in sorted(by_month.items()):
        archive_month(month, directories, exercise_dir)
    return sum(len(d) for d in by_month.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-months", type=int, default=2)
    parser.add_argument("--dir", type=Path, default=EXERCISE_DIR)
    args = parser.parse_args()
    print(f"Archived {archive_old(args.keep_months, args.dir)} exercises")


if __name__ == "__main__":
    main()
