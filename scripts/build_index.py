"""Construye el índice vectorial. Uso:
uv run python scripts/build_index.py              # Voyage (requiere VOYAGE_API_KEY)
uv run python scripts/build_index.py --fake       # sin red (tests/CI de PR/desarrollo local)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.retrieval.embedder import Embedder, FakeEmbedder, VoyageEmbedder  # noqa: E402
from app.retrieval.index import build_index, save_index  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--knowledge", default="knowledge")
    parser.add_argument("--out", default="index")
    parser.add_argument("--fake", action="store_true", help="usar FakeEmbedder (sin red)")
    args = parser.parse_args()

    settings = get_settings()
    embedder: Embedder
    if args.fake:
        embedder = FakeEmbedder()
    else:
        if settings.voyage_api_key is None:
            print("ERROR: falta VOYAGE_API_KEY (o usa --fake)", file=sys.stderr)
            return 2
        embedder = VoyageEmbedder(
            settings.voyage_api_key.get_secret_value(), settings.embedding_model, timeout_s=30.0
        )
    index = asyncio.run(build_index(Path(args.knowledge), embedder))
    save_index(index, Path(args.out))
    print(
        f"Índice: {index.manifest['chunk_count']} chunks, "
        f"modelo {index.manifest['embedding_model']}, "
        f"secciones {index.manifest['sections']} -> {args.out}/"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
