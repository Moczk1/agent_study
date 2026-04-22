from pathlib import Path
import shutil
from typing import Callable

from langchain_core.tools import tool


USER_HOME = Path.home().resolve()
MAX_TEXT_FILE_BYTES = 512 * 1024
MAX_CLIPBOARD_BYTES = 512 * 1024
MAX_COPY_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_LINES = 1000

SKIP_DIRS = {
    ".git",
    ".hg",
    ".mypy_cache",
    ".pytest_cache",
    ".reme",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "node_modules",
}

BINARY_LIKE_SUFFIXES = {
    ".bin",
    ".db",
    ".ico",
    ".jpg",
    ".jpeg",
    ".lock",
    ".pdf",
    ".png",
    ".pyc",
    ".sqlite",
    ".sqlite3",
    ".webp",
    ".zip",
}


def _is_under_home(path: Path) -> bool:
    return path == USER_HOME or path.is_relative_to(USER_HOME)


def _resolve_base(root_path: str = "") -> Path:
    if root_path.strip():
        base = Path(root_path).expanduser().resolve()
    else:
        base = USER_HOME

    if not _is_under_home(base):
        raise ValueError(f"Base path is outside the user home directory: {base}")
    if not base.exists():
        raise ValueError(f"Base path does not exist: {base}")
    if not base.is_dir():
        raise ValueError(f"Base path is not a directory: {base}")
    return base


def _resolve_managed_path(path: str, root_path: str = "") -> tuple[Path, Path]:
    base = _resolve_base(root_path)
    raw_path = Path(path).expanduser()
    candidate = raw_path.resolve() if raw_path.is_absolute() else (base / raw_path).resolve()

    if not _is_under_home(candidate):
        raise ValueError("Path is outside the user home directory.")
    return USER_HOME, candidate


def _path_has_skipped_part(path: Path, root: Path) -> bool:
    try:
        relative_parts = path.relative_to(root).parts
    except ValueError:
        return True
    return any(part in SKIP_DIRS for part in relative_parts)


def _is_text_file(path: Path, root: Path) -> bool:
    if not path.is_file() or _path_has_skipped_part(path, root):
        return False
    if path.suffix.lower() in BINARY_LIKE_SUFFIXES:
        return False
    if path.stat().st_size > MAX_TEXT_FILE_BYTES:
        return False

    try:
        with path.open("rb") as file:
            sample = file.read(2048)
    except OSError:
        return False

    return b"\x00" not in sample


def _directory_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size

    total = 0
    for child in path.rglob("*"):
        if not _is_under_home(child.resolve()):
            raise ValueError(f"Path inside directory points outside the user home directory: {child}")
        if child.is_file():
            total += child.stat().st_size
            if total > MAX_COPY_BYTES:
                return total
    return total


def create_filesystem_tools(
    get_clipboard: Callable[[], dict],
    set_clipboard: Callable[[dict], None],
):
    """Create filesystem tools bound to a FileAgent session clipboard."""

    @tool
    def list_directory(path: str, root_path: str = "", max_results: int = 100) -> str:
        """List files and directories under a local directory path."""
        try:
            root, directory = _resolve_managed_path(path, root_path)
        except ValueError as exc:
            return f"Error: {exc}"

        if not directory.exists():
            return f"Error: Directory not found: {path}"
        if not directory.is_dir():
            return f"Error: Path is not a directory: {path}"
        if _path_has_skipped_part(directory, root):
            return f"Error: Refusing to list skipped directory: {path}"

        max_results = max(1, min(max_results, 500))
        rows = []
        try:
            for child in sorted(directory.iterdir(), key=lambda item: item.name.lower()):
                if len(rows) >= max_results:
                    break
                if child.name in SKIP_DIRS:
                    continue
                kind = "dir" if child.is_dir() else "file"
                size = "-" if child.is_dir() else str(child.stat().st_size)
                relative = child.relative_to(root).as_posix()
                rows.append(f"{kind}\t{size}\t{relative}")
        except OSError as exc:
            return f"Error listing directory: {exc}"

        if not rows:
            return f"Home: {root}\nDirectory: {directory.relative_to(root).as_posix()}\nNo entries found."

        return f"Home: {root}\nDirectory: {directory.relative_to(root).as_posix()}\n" + "\n".join(rows)

    @tool
    def read_text_file(
        path: str,
        root_path: str = "",
        start_line: int = 1,
        max_lines: int = DEFAULT_MAX_LINES,
    ) -> str:
        """Read a UTF-8 compatible text file, optionally selecting a line range."""
        try:
            root, file_path = _resolve_managed_path(path, root_path)
        except ValueError as exc:
            return f"Error: {exc}"

        if not file_path.exists():
            return f"Error: File not found: {path}"
        if not _is_text_file(file_path, root):
            return f"Error: File is not a readable text file or is too large: {path}"

        start_line = max(1, start_line)
        max_lines = max(1, min(max_lines, 1000))
        end_line = start_line + max_lines - 1

        try:
            lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            return f"Error reading file: {exc}"

        selected = lines[start_line - 1 : end_line]
        if not selected:
            return f"No content at lines {start_line}-{end_line} in {path}."

        numbered_lines = [
            f"{line_no}: {line}"
            for line_no, line in enumerate(selected, start=start_line)
        ]
        return (
            f"Home: {root}\n"
            f"File: {file_path.relative_to(root).as_posix()}\n"
            + "\n".join(numbered_lines)
        )

    @tool
    def copy_text(
        path: str,
        root_path: str = "",
        start_line: int = 1,
        max_lines: int = 0,
    ) -> str:
        """Copy all or part of a text file into this agent session's clipboard."""
        try:
            root, file_path = _resolve_managed_path(path, root_path)
        except ValueError as exc:
            return f"Error: {exc}"

        if not file_path.exists():
            return f"Error: File not found: {path}"
        if not _is_text_file(file_path, root):
            return f"Error: File is not a readable text file or is too large: {path}"

        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"Error reading file: {exc}"

        line_range = "all"
        if max_lines and max_lines > 0:
            lines = text.splitlines(keepends=True)
            start_line = max(1, start_line)
            end_line = min(len(lines), start_line + max_lines - 1)
            text = "".join(lines[start_line - 1 : end_line])
            line_range = f"{start_line}-{end_line}"

        content_size = len(text.encode("utf-8"))
        if content_size > MAX_CLIPBOARD_BYTES:
            return f"Error: Copied text is too large for clipboard ({content_size} bytes)."

        set_clipboard(
            {
                "content": text,
                "source_path": str(file_path),
                "line_range": line_range,
                "byte_size": content_size,
            },
        )
        relative_path = file_path.relative_to(root).as_posix()
        return (
            f"Copied text to clipboard.\n"
            f"Home: {root}\n"
            f"Source: {relative_path}\n"
            f"Line range: {line_range}\n"
            f"Bytes: {content_size}"
        )

    @tool
    def paste_text(
        destination_path: str,
        root_path: str = "",
        mode: str = "append",
        create_parent_dirs: bool = True,
    ) -> str:
        """Paste the current clipboard text into a target file. Modes: append, overwrite, create."""
        clipboard = get_clipboard()
        content = str(clipboard.get("content") or "")
        if not content:
            return "Error: Clipboard is empty. Call copy_text before paste_text."

        try:
            root, file_path = _resolve_managed_path(destination_path, root_path)
        except ValueError as exc:
            return f"Error: {exc}"

        mode = mode.strip().lower()
        if mode not in {"append", "overwrite", "create"}:
            return "Error: mode must be one of: append, overwrite, create."
        if file_path.suffix.lower() in BINARY_LIKE_SUFFIXES:
            return f"Error: Refusing to paste into binary or unsupported file type: {destination_path}"
        if file_path.exists() and not file_path.is_file():
            return f"Error: Target exists but is not a file: {destination_path}"
        if mode == "create" and file_path.exists():
            return f"Error: File already exists: {destination_path}"

        try:
            if create_parent_dirs:
                file_path.parent.mkdir(parents=True, exist_ok=True)
            elif not file_path.parent.exists():
                return f"Error: Parent directory does not exist: {file_path.parent}"

            if mode == "append":
                with file_path.open("a", encoding="utf-8") as file:
                    file.write(content)
            else:
                file_path.write_text(content, encoding="utf-8")
        except OSError as exc:
            return f"Error pasting text: {exc}"

        relative_path = file_path.relative_to(root).as_posix()
        return (
            f"Pasted clipboard text.\n"
            f"Home: {root}\n"
            f"Destination: {relative_path}\n"
            f"Mode: {mode}\n"
            f"Bytes: {clipboard.get('byte_size', 0)}"
        )

    @tool
    def copy_path(
        source_path: str,
        destination_path: str,
        root_path: str = "",
        overwrite: bool = False,
    ) -> str:
        """Copy a file or directory to a destination path. Refuses to overwrite unless overwrite is true."""
        try:
            root, source = _resolve_managed_path(source_path, root_path)
            _, destination = _resolve_managed_path(destination_path, root_path)
        except ValueError as exc:
            return f"Error: {exc}"

        if not source.exists():
            return f"Error: Source not found: {source_path}"
        if _path_has_skipped_part(source, root) or _path_has_skipped_part(destination, root):
            return "Error: Refusing to copy skipped paths."
        if destination.exists() and not overwrite:
            return f"Error: Destination already exists: {destination_path}"

        try:
            total_size = _directory_size(source)
        except (OSError, ValueError) as exc:
            return f"Error measuring source size: {exc}"
        if total_size > MAX_COPY_BYTES:
            return f"Error: Source is too large to copy ({total_size} bytes)."

        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=overwrite)
            else:
                if destination.exists() and destination.is_dir():
                    destination = destination / source.name
                    if destination.exists() and not overwrite:
                        return f"Error: Destination already exists: {destination}"
                shutil.copy2(source, destination)
        except OSError as exc:
            return f"Error copying path: {exc}"

        return (
            f"Copied path.\n"
            f"Home: {root}\n"
            f"Source: {source.relative_to(root).as_posix()}\n"
            f"Destination: {destination.relative_to(root).as_posix()}\n"
            f"Bytes: {total_size}"
        )

    @tool
    def move_path(
        source_path: str,
        destination_path: str,
        root_path: str = "",
        overwrite: bool = False,
    ) -> str:
        """Move or rename a file or directory. Refuses to overwrite unless overwrite is true."""
        try:
            root, source = _resolve_managed_path(source_path, root_path)
            _, destination = _resolve_managed_path(destination_path, root_path)
        except ValueError as exc:
            return f"Error: {exc}"

        if not source.exists():
            return f"Error: Source not found: {source_path}"
        if _path_has_skipped_part(source, root) or _path_has_skipped_part(destination, root):
            return "Error: Refusing to move skipped paths."
        if destination.exists() and not overwrite:
            return f"Error: Destination already exists: {destination_path}"

        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and overwrite:
                if destination.is_dir():
                    shutil.rmtree(destination)
                else:
                    destination.unlink()
            shutil.move(str(source), str(destination))
        except OSError as exc:
            return f"Error moving path: {exc}"

        return (
            f"Moved path.\n"
            f"Home: {root}\n"
            f"Source: {source.relative_to(root).as_posix()}\n"
            f"Destination: {destination.relative_to(root).as_posix()}"
        )

    return [
        list_directory,
        read_text_file,
        copy_text,
        paste_text,
        copy_path,
        move_path,
    ]


def create_search_memory_tool(reme):
    @tool
    async def search_memory(query: str) -> str:
        """Search long-term memory only for explicit references to past preferences, prior sessions, or historical decisions."""
        if reme is None:
            return "记忆系统未启用。"

        result = await reme.memory_search(query=query, max_results=5)
        return str(result.content or "没有找到相关记忆。")

    return search_memory


filesystem_tool_factory = create_filesystem_tools
