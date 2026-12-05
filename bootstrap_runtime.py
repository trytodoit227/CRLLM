import importlib
import os
import sys
from pathlib import Path


def _iter_local_bytecode_files(project_root: Path):
    for cache_dir in project_root.rglob("__pycache__"):
        if not cache_dir.is_dir():
            continue
        for pyc_file in cache_dir.glob("*.pyc"):
            if pyc_file.is_file():
                yield pyc_file


def _remove_file_if_exists(path: Path) -> bool:
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


def _prune_empty_pycache_dirs(project_root: Path) -> None:
    cache_dirs = sorted(
        (path for path in project_root.rglob("__pycache__") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for cache_dir in cache_dirs:
        try:
            next(cache_dir.iterdir())
        except StopIteration:
            try:
                cache_dir.rmdir()
            except OSError:
                pass
        except OSError:
            continue


def bootstrap_local_imports(project_root=None, module_names=None, *, disable_bytecode=True) -> Path:
    project_root = Path(project_root or Path(__file__).resolve().parent).resolve()

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    if disable_bytecode:
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        sys.dont_write_bytecode = True

    for module_name in module_names or ():
        sys.modules.pop(module_name, None)

    removed_any = False
    for pyc_file in _iter_local_bytecode_files(project_root):
        removed_any = _remove_file_if_exists(pyc_file) or removed_any

    importlib.invalidate_caches()
    if removed_any:
        _prune_empty_pycache_dirs(project_root)

    return project_root
