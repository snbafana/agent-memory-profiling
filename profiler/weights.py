"""One-time optional download. No access to Codex state."""

import os
import subprocess
from pathlib import Path

MODEL = Path.home() / ".cache" / "memory-profiler" / "qwen-1.5b"
REV = "8b403126fc14f14cfc99bb4cfa72ecbc129ea677"

if __name__ == "__main__":
    os.umask(0o077)
    MODEL.mkdir(parents=True, exist_ok=True)
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "model.safetensors.index.json",
        "model.safetensors",
    ):
        path = MODEL / name
        if path.exists():
            continue
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "900",
                "-o",
                str(tmp),
                f"https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/resolve/{REV}/{name}",
            ],
            check=True,
        )
        tmp.replace(path)
        print(name, path.stat().st_size, flush=True)
