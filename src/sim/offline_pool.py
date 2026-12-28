"""Optional adapter for running the upstream NathanNT-engine replay worker in a read-only Linux namespace.

This module can be imported safely without ``NathanNT-engine`` installed (allowing all pure-Python
planning, skill, geometry, noise-model, and unit-test workflows to run anywhere).
To execute live native simulations, install the upstream MIT-licensed ``NathanNT-engine``
at ``./NathanNT-engine`` or set ``COC_ENGINE_DIR=/path/to/NathanNT-engine``.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import sys
import tarfile
import tempfile

from src.paths import ENGINE_DIR
from src.sim.replay_alignment import (
    LIVE_COMBAT_KILL_SWITCHES,
    apply_csv_combat_patches,
    normalize_replay_document,
)

REPLAY = ENGINE_DIR / "tools/clash-replay"
ARCHIVE = Path(
    os.environ.get("COC_ANDROID_ARCHIVE")
    or (ENGINE_DIR / ".tools/game-runtime/android-api34-x86_64.tar")
)
ROOT = "/data/local/tmp/clash-bundle"

_ENGINE_AVAILABLE = False
_ENGINE_IMPORT_ERROR: Exception | None = None
clash_sim = None  # type: ignore[assignment]
DEFAULT_BUNDLE = None  # type: ignore[assignment]
ReplayPool: type = object
encode_document = None  # type: ignore[assignment]

if REPLAY.is_dir():
    try:
        if str(REPLAY) not in sys.path:
            sys.path.insert(0, str(REPLAY))
        import clash_sim as _clash_sim  # type: ignore[import-not-found]
        _clash_sim.MAX_TICKS = 16_000  # Full 30s prep + 180s battle (11250t) + settle buffer
        from prepare_game import DEFAULT_BUNDLE as _DEFAULT_BUNDLE  # type: ignore[import-not-found]
        from clash_sim import ReplayPool as _ReplayPool, encode_document as _encode_document  # type: ignore[import-not-found]

        clash_sim = _clash_sim
        DEFAULT_BUNDLE = _DEFAULT_BUNDLE
        ReplayPool = _ReplayPool
        encode_document = _encode_document
        _ENGINE_AVAILABLE = True
    except Exception as exc:  # pragma: no cover - optional native engine
        _ENGINE_IMPORT_ERROR = exc


def _require_engine() -> None:
    if not _ENGINE_AVAILABLE:
        detail = f" ({_ENGINE_IMPORT_ERROR})" if _ENGINE_IMPORT_ERROR else ""
        raise RuntimeError(
            "Native simulation engine not found at "
            f"{ENGINE_DIR}. Install upstream NathanNT-engine (MIT) and configure "
            f"COC_ENGINE_DIR to run native WSL2/Linux simulations{detail}."
        )


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def install(root: Path, *, apply_combat_patches: bool = False) -> list[str]:
    _require_engine()
    allowed = {
        p for p in (REPLAY / "bionic-files.txt").read_text(encoding="utf-8").splitlines()
        if p and not p.startswith("#")
    }
    with tarfile.open(ARCHIVE, "r:") as archive:
        if set(archive.getnames()) != allowed:
            raise ValueError("Check the API 34 archive against bionic-files.txt")
        links = []
        for member in archive:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(member.name)
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if member.issym():
                links.append((path, member.linkname))
            elif member.isfile() or member.islnk():
                with archive.extractfile(member) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            else:
                raise ValueError(member.name)
        for path, target in links:
            safe = root / target.lstrip("/") if target.startswith("/") else path.parent / target
            if not safe.resolve().is_relative_to(root):
                raise ValueError(target)
            path.symlink_to(os.path.relpath(safe, path.parent))
    dest = root / ROOT.lstrip("/")
    shutil.copytree(DEFAULT_BUNDLE, dest)
    if apply_combat_patches:
        apply_csv_combat_patches(dest / "assets/logic")
    linker = "/apex/com.android.runtime/bin/linker64"
    (root / linker[1:]).chmod(0o755)
    (dest / "replay-worker").chmod(0o755)
    for directory in ("dev", "proc"):
        (root / directory).mkdir(exist_ok=True)
    return [
        "bwrap", "--unshare-user", "--unshare-net", "--unshare-pid",
        "--unshare-ipc", "--unshare-uts", "--cap-drop", "ALL", "--ro-bind", str(root), "/",
        "--proc", "/proc", "--dev", "/dev", "--clearenv", "--setenv", "LD_LIBRARY_PATH", ROOT + "/lib",
        "--chdir", "/", linker, ROOT + "/replay-worker", ROOT + "/lib/libg.so", ROOT + "/assets",
    ]


class AlignedReplayPool(ReplayPool):
    """ReplayPool that automatically injects verified combat KillSwitches into documents."""

    def __init__(
        self,
        *args,
        kill_switches=None,
        overwrite_kill_switches: bool = False,
        attacker_gold=None,
        **kwargs,
    ):
        _require_engine()
        super().__init__(*args, **kwargs)
        self._kill_switches = kill_switches
        self._overwrite_kill_switches = overwrite_kill_switches
        self._attacker_gold = attacker_gold

    def _align(self, document):
        if isinstance(document, dict):
            return normalize_replay_document(
                document,
                attacker_gold=self._attacker_gold,
                kill_switches=self._kill_switches,
                overwrite_kill_switches=self._overwrite_kill_switches,
            )
        return document

    def run(self, document, *args, **kwargs):
        return super().run(self._align(document), *args, **kwargs)

    def session(self, document, *args, **kwargs):
        return super().session(self._align(document), *args, **kwargs)


@contextmanager
def runtime(backend: str = "linux", *, apply_combat_patches: bool = False):
    _require_engine()
    clash_sim.REQUEST_SECONDS = 120
    clash_sim.MAX_TICKS = 16_000
    if backend != "linux":
        raise ValueError(f"Unsupported backend {backend!r}; offline Linux x86_64 namespace is required.")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Native offline simulation requires x86_64 Linux (or WSL2).")
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="coc-offline-") as tmp:
        yield dict(worker_command=install(Path(tmp), apply_combat_patches=apply_combat_patches))
