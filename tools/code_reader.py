from pathlib import Path

from langchain_core.tools import tool


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 256 * 1024
DEFAULT_MAX_LINES = 1000
MAX_SEARCH_RESULTS = 80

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

SKIP_SUFFIXES = {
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


def _resolve_root(root_path: str = "") -> Path:
    if root_path.strip():
        root = Path(root_path).expanduser().resolve()
    else:
        root = DEFAULT_PROJECT_ROOT

    if not root.exists():
        raise ValueError(f"Project root does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"Project root is not a directory: {root}")
    return root


def _require_root_path(root_path: str) -> str | None:
    if root_path.strip():
        return None
    return (
        "Error: root_path is required for project-wide code reading. "
        "Only call this tool when the user explicitly provides a local project root path."
    )


def _resolve_project_path(path: str, root_path: str = "") -> tuple[Path, Path]:
    root = _resolve_root(root_path)
    raw_path = Path(path).expanduser()
    candidate = raw_path.resolve() if raw_path.is_absolute() else (root / raw_path).resolve()

    if not candidate.is_relative_to(root):
        raise ValueError("Path is outside the selected project root.")
    return root, candidate


def _is_skipped(path: Path, root: Path) -> bool:
    relative_parts = path.relative_to(root).parts
    return any(part in SKIP_DIRS for part in relative_parts) or path.suffix.lower() in SKIP_SUFFIXES


def _is_text_file(path: Path, root: Path) -> bool:
    if not path.is_file() or _is_skipped(path, root):
        return False
    if path.stat().st_size > MAX_FILE_BYTES:
        return False

    try:
        with path.open("rb") as file:
            sample = file.read(2048)
    except OSError:
        return False

    return b"\x00" not in sample


@tool
def list_project_files(root_path: str = "", query: str = "", max_results: int = 100) -> str:
    """List readable files only when the user explicitly provides a local project root path as root_path."""
    root_error = _require_root_path(root_path)
    if root_error:
        return root_error

    try:
        root = _resolve_root(root_path)
    except ValueError as exc:
        return f"Error: {exc}"

    query = query.strip().lower()
    max_results = max(1, min(max_results, 500))

    matches = []
    for path in root.rglob("*"):
        if len(matches) >= max_results:
            break
        if not _is_text_file(path, root):
            continue

        relative_path = path.relative_to(root).as_posix()
        if query and query not in relative_path.lower():
            continue
        matches.append(relative_path)

    if not matches:
        return "No matching readable project files found."

    return f"Project root: {root}\n" + "\n".join(matches)


@tool
def read_project_file(
    path: str,
    root_path: str = "",
    start_line: int = 1,
    max_lines: int = DEFAULT_MAX_LINES,
) -> str:
    """Read a text/code file only when the user explicitly provides a local file path or a root_path plus relative path."""
    if not Path(path).expanduser().is_absolute():
        root_error = _require_root_path(root_path)
        if root_error:
            return root_error

    try:
        root, file_path = _resolve_project_path(path, root_path)
    except ValueError as exc:
        return f"Error: {exc}"

    if not file_path.exists():
        return f"Error: File not found: {path}"
    if not _is_text_file(file_path, root):
        return f"Error: File is not a readable text file or is too large: {path}"

    start_line = max(1, start_line)
    max_lines = max(1, min(max_lines, 500))
    end_line = start_line + max_lines - 1

    try:
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"Error reading file: {exc}"

    selected = lines[start_line - 1 : end_line]
    if not selected:
        return f"No content at lines {start_line}-{end_line} in {path}."

    numbered_lines = [f"{line_no}: {line}" for line_no, line in enumerate(selected, start=start_line)]
    return f"Project root: {root}\nFile: {file_path.relative_to(root).as_posix()}\n" + "\n".join(numbered_lines)


@tool
def search_project_code(root_path: str = "", pattern: str = "", max_results: int = MAX_SEARCH_RESULTS) -> str:
    """Search readable files only when the user explicitly provides a local project root path as root_path."""
    root_error = _require_root_path(root_path)
    if root_error:
        return root_error

    try:
        root = _resolve_root(root_path)
    except ValueError as exc:
        return f"Error: {exc}"

    pattern = pattern.strip()
    if not pattern:
        return "Error: Empty search pattern."

    max_results = max(1, min(max_results, 200))
    matches = []

    for path in root.rglob("*"):
        if len(matches) >= max_results:
            break
        if not _is_text_file(path, root):
            continue

        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue

        for line_no, line in enumerate(lines, start=1):
            if pattern in line:
                relative_path = path.relative_to(root).as_posix()
                matches.append(f"{relative_path}:{line_no}: {line.strip()}")
                if len(matches) >= max_results:
                    break

    if not matches:
        return f"No matches found for: {pattern}"

    return f"Project root: {root}\n" + "\n".join(matches)


code_reader_tools = [list_project_files, read_project_file, search_project_code]


# if __name__ == "__main__" :
#     content = read_project_file("/home/moczkrin/Developer/agent/tools/code_reader.py")

#     print(f"content:{content}")