"""Safe decoding for uploaded product photos."""

from __future__ import annotations

from io import BytesIO

from PIL import Image, UnidentifiedImageError

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageInputError(ValueError):
    """Raised when an uploaded file is not a supported product image."""


def decode_product_image(data: bytes) -> Image.Image:
    if not data:
        raise ImageInputError("File gambar kosong.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageInputError("Ukuran gambar melebihi batas 8 MiB.")

    try:
        with Image.open(BytesIO(data)) as opened:
            if opened.format not in ALLOWED_IMAGE_FORMATS:
                raise ImageInputError("Gunakan gambar JPEG, PNG, atau WebP.")
            if opened.width * opened.height > MAX_IMAGE_PIXELS:
                raise ImageInputError("Resolusi gambar terlalu besar.")
            opened.verify()

        with Image.open(BytesIO(data)) as opened:
            return opened.convert("RGB")
    except ImageInputError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageInputError("File tidak berisi gambar yang valid.") from exc
