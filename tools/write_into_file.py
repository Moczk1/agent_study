from pathlib import Path

from langchain_core.tools import tool


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_WRITE_BYTES = 512 * 1024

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
        "Error: root_path is required when writing to a relative project file path. "
        "Only call this tool when the user explicitly provides a local project root path "
        "or an absolute file path under the default project root."
    )


def _resolve_project_path(path: str, root_path: str = "") -> tuple[Path, Path]:
    root = _resolve_root(root_path)
    raw_path = Path(path).expanduser()
    candidate = raw_path.resolve() if raw_path.is_absolute() else (root / raw_path).resolve()

    if not candidate.is_relative_to(root):
        raise ValueError("Path is outside the selected project root.")
    return root, candidate


def _is_binary_like_path(path: Path) -> bool:
    return path.suffix.lower() in SKIP_SUFFIXES


@tool
def write_into_file(
    path: str,
    content: str,
    root_path: str = "",
    mode: str = "overwrite",
    create_parent_dirs: bool = True,
) -> str:
    """
    Text editing operations. Writes the content to a file. Modes allow overwrite, append, and create operations.
    Write generated code or text into a user-specified project file path.
    """
    
    if not Path(path).expanduser().is_absolute():
        root_error = _require_root_path(root_path)
        if root_error:
            return root_error

    try:
        root, file_path = _resolve_project_path(path, root_path)
    except ValueError as exc:
        return f"Error: {exc}"

    mode = mode.strip().lower()
    if mode not in {"overwrite", "append", "create"}:
        return "Error: mode must be one of: overwrite, append, create."

    if _is_binary_like_path(file_path):
        return f"Error: Refusing to write binary or unsupported file type: {path}"

    content_size = len(content.encode("utf-8"))
    if content_size > MAX_WRITE_BYTES:
        return f"Error: Content is too large to write ({content_size} bytes)."

    if file_path.exists() and not file_path.is_file():
        return f"Error: Target path exists but is not a file: {path}"

    if mode == "create" and file_path.exists():
        return f"Error: File already exists: {path}"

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
        return f"Error writing file: {exc}"

    relative_path = file_path.relative_to(root).as_posix()
    return (
        f"Project root: {root}\n"
        f"File: {relative_path}\n"
        f"Mode: {mode}\n"
        f"Wrote {content_size} bytes."
    )


file_writer_tools = [write_into_file]


# if __name__ == "__main__" :
#     # DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents
#     # for index, content in enumerate(DEFAULT_PROJECT_ROOT):
    #     print(f"{content}")