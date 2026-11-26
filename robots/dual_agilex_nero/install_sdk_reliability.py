"""Stage and review the Nero SDK reliability patch without importing the SDK.

--sdk-root names the directory containing pyAgxArm. Dry-run is the default;
--apply creates SHA256-named backups and atomically replaces validated files.
No CAN connection, process restart, enable, stop or robot command is performed.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile


PATCH_PATH = Path(__file__).with_name("sdk_reliability.patch")
TARGETS = (
    Path("pyAgxArm/protocols/can_protocol/drivers/nero/default/driver.py"),
    Path("pyAgxArm/protocols/can_protocol/comms/can_comm.py"),
    Path("pyAgxArm/protocols/can_protocol/drivers/core/driver_context.py"),
)
BACKUP_TAG = ".before-nero-sdk-reliability-v1."


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class FilePlan:
    relative: Path
    original: bytes
    updated: bytes
    mode: int
    identity: tuple[int, int]

    @property
    def original_sha256(self):
        return sha256(self.original)

    @property
    def updated_sha256(self):
        return sha256(self.updated)

    def backup_path(self, root):
        path = root / self.relative
        return path.with_name(path.name + BACKUP_TAG + self.original_sha256)


def _safe_file(root: Path, relative: Path) -> Path:
    path = root
    for component in relative.parts:
        path = path / component
        if path.is_symlink():
            raise ValueError(f"Refusing a symbolic link in SDK source path: {path}")
    if not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"Expected a regular SDK source file: {path}")
    return path


def _patch(stage: Path, *, reverse=False, dry_run=False):
    executable = shutil.which("patch")
    if executable is None:
        raise RuntimeError("The patch executable is required; no SDK files were changed")
    # --forward also suppresses GNU patch's automatic "Ignoring -R" fallback;
    # without it, a mixed original/patched tree can look fully installed.
    command = [executable, "--batch", "--forward", "--fuzz=0", "-p1",
               "--input", str(PATCH_PATH.resolve())]
    if reverse:
        command.append("--reverse")
    if dry_run:
        command.append("--dry-run")
    return subprocess.run(command, cwd=stage, capture_output=True, text=True, check=False)


def prepare(sdk_root: Path):
    """Return staged changes; an already fully installed patch returns unchanged files."""
    root = Path(sdk_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("--sdk-root must be a directory containing pyAgxArm")
    # Keep the trusted patch's file scope explicit, including when it is updated.
    headers = [line[6:] for line in PATCH_PATH.read_text().splitlines() if line.startswith("+++ b/")]
    if set(headers) != {str(path) for path in TARGETS} or len(headers) != len(TARGETS):
        raise ValueError("SDK patch targets differ from the installer's reviewed file list")
    initial = []
    with tempfile.TemporaryDirectory(prefix="nero-sdk-reliability-") as temporary:
        stage = Path(temporary)
        for relative in TARGETS:
            source = _safe_file(root, relative)
            before = source.stat()
            original = source.read_bytes()
            after = source.stat()
            if (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size) != (
                    after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size):
                raise RuntimeError(f"SDK source changed while reading: {source}")
            ast.parse(original, filename=str(source))
            staged = stage / relative
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(original)
            initial.append(FilePlan(relative, original, original, stat.S_IMODE(after.st_mode),
                                    (after.st_dev, after.st_ino)))
        forward = _patch(stage, dry_run=True)
        if forward.returncode:
            reverse = _patch(stage, reverse=True, dry_run=True)
            if reverse.returncode:
                raise ValueError("SDK source is unknown or partially patched; no files changed.\n"
                                 + forward.stdout + forward.stderr)
            return root, initial, True
        applied = _patch(stage)
        if applied.returncode:
            raise RuntimeError("Staged SDK patch failed; no source files changed.\n"
                               + applied.stdout + applied.stderr)
        plans = []
        for item in initial:
            updated = (stage / item.relative).read_bytes()
            ast.parse(updated, filename=str(item.relative))
            compile(updated, str(item.relative), "exec")
            if updated == item.original:
                raise ValueError(f"Expected reviewed patch to change {item.relative}")
            plans.append(FilePlan(item.relative, item.original, updated, item.mode, item.identity))
    return root, plans, False


def _assert_unchanged(root: Path, plans):
    for item in plans:
        path = _safe_file(root, item.relative)
        info = path.stat()
        if ((info.st_dev, info.st_ino) != item.identity or stat.S_IMODE(info.st_mode) != item.mode
                or sha256(path.read_bytes()) != item.original_sha256):
            raise RuntimeError(f"SDK source changed after review; refusing to overwrite: {path}")


def _backup(root: Path, item: FilePlan):
    backup = item.backup_path(root)
    if backup.exists() or backup.is_symlink():
        if backup.is_symlink() or not backup.is_file() or sha256(backup.read_bytes()) != item.original_sha256:
            raise FileExistsError(f"Refusing a different or unsafe SDK backup: {backup}")
        return
    descriptor = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, item.mode)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(item.original)
        stream.flush()
        os.fsync(stream.fileno())
        os.fchmod(stream.fileno(), item.mode)


def _atomic_replace(path: Path, data: bytes, mode: int):
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), mode)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def install(sdk_root: Path, apply=False):
    root, plans, installed = prepare(sdk_root)
    result = dict(sdk_root=str(root), apply=apply, already_installed=installed,
                  sdk_imported=False, can_opened=False, service_restarted=False,
                  files=[dict(path=str(root / item.relative), source_sha256=item.original_sha256,
                              result_sha256=item.updated_sha256,
                              backup=None if installed else str(item.backup_path(root))) for item in plans])
    if not apply or installed:
        return result
    _assert_unchanged(root, plans)
    for item in plans:
        _backup(root, item)
    _assert_unchanged(root, plans)
    written = []
    try:
        for item in plans:
            # Re-check every remaining source before each atomic replacement.
            _assert_unchanged(root, [pending for pending in plans if pending not in written])
            _atomic_replace(root / item.relative, item.updated, item.mode)
            written.append(item)
    except Exception as exc:
        rollback_conflicts = []
        for item in reversed(written):
            path = root / item.relative
            try:
                _safe_file(root, item.relative)
                if sha256(path.read_bytes()) != item.updated_sha256:
                    raise RuntimeError("source was edited after this installer wrote it")
                _atomic_replace(path, item.original, item.mode)
            except Exception as rollback_error:
                rollback_conflicts.append(f"{path}: {rollback_error}")
        if rollback_conflicts:
            raise RuntimeError("SDK install interrupted; preserved concurrent edits. Restore only after review "
                               "from SHA-named backups: " + "; ".join(rollback_conflicts)) from exc
        raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-root", type=Path, required=True,
                        help="SDK source parent containing the pyAgxArm directory")
    parser.add_argument("--apply", action="store_true", help="Apply staged changes with SHA256 backups")
    args = parser.parse_args()
    print(json.dumps(install(args.sdk_root, args.apply), indent=2))


if __name__ == "__main__":
    main()
