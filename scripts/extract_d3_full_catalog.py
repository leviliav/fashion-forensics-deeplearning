"""Fast GPU batch extraction harness (D3 backup helper).

Allows D4 to help D3 extract full-catalog embeddings & attribute probabilities across
all ~105k resized H&M images on Colab/Kaggle GPU in `eval()` mode with AMP fp16.

To hook in D3's exact model, pass `--model-loader my_module:load_model`, where:
    def load_model(checkpoint_path: str | None) -> torch.nn.Module: ...
and `model(images)` returns a tuple or dict containing:
    - `(embedding, type_logits, colour_logits)` OR
    - `{"embedding": ..., "type_probs": ..., "colour_probs": ...}`

Run from repo root:
  python -m scripts.extract_d3_full_catalog ^
    --model-loader src.vision.export:load_model ^
    --checkpoint path/to/d3_best.ckpt ^
    --output data/processed/d3_image_features.parquet
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.evaluation import baselines as b
from src.models.dataset import DEFAULT_D3_IMAGE_PATH

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def _load_image_tensor(path: Path, image_size: int) -> torch.Tensor:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.size != (image_size, image_size):
            rgb = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


class _ArticleImageDataset(Dataset):
    def __init__(self, article_ids: list[str], image_paths: list[Path], image_size: int):
        self.article_ids = article_ids
        self.image_paths = image_paths
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.article_ids)

    def __getitem__(self, idx: int) -> tuple[str, torch.Tensor]:
        return self.article_ids[idx], _load_image_tensor(self.image_paths[idx], self.image_size)


def _discover_images(images_dir: Path, mapping_path: Path | None) -> tuple[list[str], list[Path]]:
    if mapping_path is not None and mapping_path.is_file():
        df = pd.read_parquet(mapping_path)
        id_col = "article_id"
        path_col = next(
            (c for c in df.columns if c in ("processed_image_path", "image_path", "path", "file_path")),
            None,
        )
        if id_col in df.columns and path_col is not None:
            ids: list[str] = []
            paths: list[Path] = []
            padded = b.pad_id(df[id_col])
            for aid, raw_p in zip(padded, df[path_col]):
                if pd.isna(raw_p):
                    continue
                p = Path(str(raw_p))
                if not p.is_file():
                    p = images_dir / p.name
                if p.is_file():
                    ids.append(str(aid))
                    paths.append(p)
            return ids, paths

    # Fallback: scan images_dir for *.jpg / *.jpeg / *.png named after article_id
    found: list[tuple[str, Path]] = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        for p in images_dir.rglob(ext):
            if p.stem.isdigit():
                found.append((p.stem.zfill(10), p))
    found.sort(key=lambda item: item[0])
    return [a for a, _ in found], [p for _, p in found]


def _resolve_loader(spec: str):
    if ":" not in spec:
        raise ValueError(f"--model-loader must be 'module.path:callable', got {spec!r}.")
    mod_name, fn_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


def _unpack_outputs(raw: Any, apply_softmax: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(raw, dict):
        emb = raw.get("embedding", raw.get("image_embedding"))
        t_out = raw.get("type_probs", raw.get("type_logits", raw.get("product_type")))
        c_out = raw.get("colour_probs", raw.get("colour_logits", raw.get("colour")))
        is_probs = "type_probs" in raw and "colour_probs" in raw
    elif isinstance(raw, (tuple, list)) and len(raw) == 3:
        emb, t_out, c_out = raw
        is_probs = False
    else:
        raise TypeError("Model must return (emb, type_out, colour_out) or dict with those keys.")

    if apply_softmax and not is_probs:
        t_out = F.softmax(t_out, dim=-1)
        c_out = F.softmax(c_out, dim=-1)
    return emb, t_out, c_out


@torch.inference_mode()
def run_extraction(
    *,
    model: torch.nn.Module,
    article_ids: list[str],
    image_paths: list[Path],
    output_path: Path,
    image_size: int = 224,
    batch_size: int = 256,
    num_workers: int = 4,
    apply_softmax: bool = True,
    device: str = "auto",
    expected_image_dim: int = 512,
    expected_type_dim: int = 45,
    expected_colour_dim: int = 36,
) -> Path:
    if len(article_ids) != len(image_paths):
        raise ValueError("article_ids and image_paths must have the same length.")
    if image_size < 1 or batch_size < 1 or num_workers < 0:
        raise ValueError("image_size/batch_size must be positive and num_workers non-negative.")
    expected_dims = (expected_image_dim, expected_type_dim, expected_colour_dim)
    if any(dim < 1 for dim in expected_dims):
        raise ValueError("Expected D3 feature dimensions must be positive.")

    normalized_ids = b.pad_id(pd.Series(article_ids)).astype(str).tolist()
    invalid_ids = [aid for aid in normalized_ids if len(aid) != 10 or not aid.isdigit()]
    if invalid_ids:
        raise ValueError(f"D3 article_id values must normalize to 10 digits; invalid examples: {invalid_ids[:5]}.")
    if len(set(normalized_ids)) != len(normalized_ids):
        raise ValueError("Duplicate article_id values found; export one image per article.")
    if not normalized_ids:
        raise ValueError("No images were supplied for D3 extraction.")

    resolved_device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    use_amp = resolved_device.type == "cuda"
    model = model.to(resolved_device).eval()

    ds = _ArticleImageDataset(normalized_ids, image_paths, image_size=image_size)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_amp,
    )

    out_ids: list[str] = []
    out_embs: list[list[float]] = []
    out_type: list[list[float]] = []
    out_colour: list[list[float]] = []
    expected_dims = (expected_image_dim, expected_type_dim, expected_colour_dim)

    total = len(ds)
    for step, (batch_ids, imgs) in enumerate(loader, start=1):
        imgs = imgs.to(resolved_device, non_blocking=True)
        with torch.amp.autocast(device_type=resolved_device.type, enabled=use_amp):
            raw = model(imgs)
        emb, t_probs, c_probs = _unpack_outputs(raw, apply_softmax=apply_softmax)

        matrices = tuple(torch.as_tensor(value) for value in (emb, t_probs, c_probs))
        names = ("image_embedding", "type probabilities", "colour probabilities")
        for matrix, name, expected_dim in zip(matrices, names, expected_dims):
            if matrix.ndim != 2 or matrix.shape != (imgs.shape[0], expected_dim):
                raise ValueError(
                    f"Model {name} must have shape ({imgs.shape[0]}, {expected_dim}); "
                    f"received {tuple(matrix.shape)}."
                )
            if not torch.isfinite(matrix).all():
                raise ValueError(f"Model {name} contains NaN or Inf values.")
        emb, t_probs, c_probs = matrices

        out_ids.extend(list(batch_ids))
        out_embs.extend(emb.float().cpu().numpy().tolist())
        out_type.extend(t_probs.float().cpu().numpy().tolist())
        out_colour.extend(c_probs.float().cpu().numpy().tolist())

        if step % 25 == 0 or len(out_ids) == total:
            print(f"Extracted {len(out_ids)}/{total} images...")

    df = pd.DataFrame(
        {
            "article_id": out_ids,
            "image_embedding": out_embs,
            "pred_product_type_probs": out_type,
            "pred_colour_probs": out_colour,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")
    return output_path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Deterministic GPU batch extractor for D3 full catalog")
    p.add_argument("--model-loader", required=True, help="Import path 'module:load_model'")
    p.add_argument("--checkpoint", default=None, help="Path to D3 trained checkpoint")
    p.add_argument("--images-dir", type=Path, default=b.PROCESSED / "images")
    p.add_argument(
        "--image-mapping",
        type=Path,
        default=b.PROCESSED / "article_processed_image_mapping.parquet",
    )
    p.add_argument("--output", type=Path, default=DEFAULT_D3_IMAGE_PATH)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--expected-image-dim", type=int, default=512)
    p.add_argument("--expected-type-dim", type=int, default=45)
    p.add_argument("--expected-colour-dim", type=int, default=36)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--already-probs", action="store_true", help="Skip softmax on type/colour outputs")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    loader_fn = _resolve_loader(args.model_loader)
    model = loader_fn(args.checkpoint)
    ids, paths = _discover_images(args.images_dir, args.image_mapping)
    if not ids:
        raise FileNotFoundError(f"No images found under {args.images_dir}.")

    print(f"Discovered {len(ids)} images. Starting deterministic eval() extraction...")
    run_extraction(
        model=model,
        article_ids=ids,
        image_paths=paths,
        output_path=args.output,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        apply_softmax=not args.already_probs,
        device=args.device,
        expected_image_dim=args.expected_image_dim,
        expected_type_dim=args.expected_type_dim,
        expected_colour_dim=args.expected_colour_dim,
    )


if __name__ == "__main__":
    main()
