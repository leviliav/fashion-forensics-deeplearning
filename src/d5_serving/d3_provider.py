"""Build the D3 provider from an out-of-tree D3 handoff directory."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any


def _required_path(name: str, root: Path, default_name: str) -> Path:
    configured = os.getenv(name, "").strip()
    path = Path(configured).expanduser() if configured else root / default_name
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"File untuk `{name}` tidak ditemukan: {path}. "
            "Set environment variable ke artifact D3 yang sesuai."
        )
    return path


def _load_d3_module(provider_file: Path) -> Any:
    module_name = "_d5_external_d3_provider_" + hashlib.sha1(
        str(provider_file).encode("utf-8")
    ).hexdigest()[:12]
    module = sys.modules.get(module_name)
    if module is not None:
        return module

    spec = importlib.util.spec_from_file_location(module_name, provider_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Modul D3 tidak dapat dimuat dari {provider_file}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def create_provider() -> Any:
    """Load the provided D3 model, mappings, and earlier-product catalog."""
    source_root_value = os.getenv("D5_D3_SOURCE_ROOT", "").strip()
    if not source_root_value:
        raise RuntimeError(
            "Atur `D5_D3_SOURCE_ROOT` ke folder D3 yang berisi `d3_provider.py`."
        )
    source_root = Path(source_root_value).expanduser().resolve()
    provider_file = source_root / "d3_provider.py"
    if not provider_file.is_file():
        raise FileNotFoundError(f"Provider D3 tidak ditemukan: {provider_file}")

    checkpoint = _required_path(
        "D5_D3_CHECKPOINT", source_root, "dual_head_resnet18_subset.pt"
    )
    mappings = _required_path("D5_D3_MAPPINGS", source_root, "label_mappings.json")
    catalog = _required_path(
        "D5_D3_CATALOG_PARQUET", source_root, "d3_catalog_test.parquet"
    )
    module = _load_d3_module(provider_file)
    factory = getattr(module, "create_d3_provider", None)
    if not callable(factory):
        raise TypeError("`d3_provider.py` harus menyediakan `create_d3_provider`.")

    device = os.getenv("D5_D3_DEVICE", "").strip() or None
    provider = factory(
        checkpoint_path=checkpoint,
        mappings_path=mappings,
        catalog_parquet_path=catalog,
        device=device,
        top_k=5,
    )
    if getattr(getattr(provider, "index_embeddings", None), "shape", (0,))[0] == 0:
        raise RuntimeError(
            "Provider D3 tidak memuat gambar katalog. Pastikan kolom "
            "`processed_image_path` pada parquet menunjuk ke file gambar yang tersedia."
        )
    return provider
