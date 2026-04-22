import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parents[1]
_reme_source = _repo_root / "ReMe"
if _reme_source.exists():
    sys.path.insert(0, str(_reme_source))

from reme.reme_light import ReMeLight


async def build_reme():
    reme = ReMeLight(
        working_dir=".reme",
        llm_api_key="ollama",
        llm_base_url="http://127.0.0.1:11434/v1",
        default_as_llm_config={
            "model_name": "qwen3-coder:30b",
        },
        default_file_store_config={
            "fts_enabled": True,
            "vector_enabled": False,
        },
        enable_load_env=False,
    )
    await reme.start()
    return reme
