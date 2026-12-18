"""
embeddings.py - Generate multimodal embeddings using Google's Gemini API.

This module uses the official `google-genai` SDK and the `gemini-embedding-2`
model. Because `gemini-embedding-2` is natively multimodal, BOTH text strings
and images are converted into numerical vectors in the exact same vector space.
That is what makes cross-modal search (text <-> image) possible!
"""

import io
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image, UnidentifiedImageError

# Load environment variables from a local `.env` file (if present).
load_dotenv()

# Official natively multimodal embedding model ID.
# Note: `gemini-embedding-2` produces 3072-dimensional vectors by default.
# All items stored in the same ChromaDB collection MUST use the same model
# and the exact same number of dimensions.
MODEL_NAME = "gemini-embedding-2"

# Optional Matryoshka dimension setting (e.g., 768, 1536, or 3072).
# If not set in `.env`, we pass None so the API uses its default (3072).
DEFAULT_DIMENSIONS = 3072

# Image formats supported by Pillow conversion and Gemini inline image input.
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Keep image inputs reasonable in size so uploads stay fast and lightweight.
MAX_IMAGE_SIDE_PX = 1024


class EmbeddingError(Exception):
    """Raised when embedding generation fails with a beginner-friendly message."""


def get_embedding_dimensions() -> int:
    """Return the configured embedding vector length (defaults to 3072).

    Every vector stored in the database must share this exact length so that
    distances between vectors can be computed mathematically.
    """
    raw_value = os.getenv("EMBEDDING_DIMENSIONS", "").strip()
    if not raw_value:
        return DEFAULT_DIMENSIONS

    try:
        dims = int(raw_value)
    except ValueError as exc:
        raise EmbeddingError(
            f"EMBEDDING_DIMENSIONS must be an integer (got '{raw_value}'). "
            "Recommended values: 768, 1536, or 3072."
        ) from exc

    if not (128 <= dims <= 3072):
        raise EmbeddingError(
            f"EMBEDDING_DIMENSIONS must be between 128 and 3072 (got {dims})."
        )
    return dims


def get_api_key(override_key: Optional[str] = None) -> str:
    """Read the Gemini API key from an explicit override or environment variable."""
    api_key = (override_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise EmbeddingError(
            "GEMINI_API_KEY is not configured. Copy `.env.example` to `.env`, "
            "paste your free Google AI Studio key, and restart the app."
        )
    return api_key


def create_genai_client(api_key: Optional[str] = None) -> genai.Client:
    """Initialize and return the official Google GenAI SDK client."""
    resolved_key = get_api_key(api_key)
    return genai.Client(api_key=resolved_key)


def _build_embed_config(output_dimensionality: int) -> types.EmbedContentConfig:
    """Build the config object passed to `client.models.embed_content`.

    Note: `gemini-embedding-2` does NOT use the legacy `task_type` parameter,
    and automatically normalizes truncated vectors when `output_dimensionality`
    is smaller than 3072.
    """
    if output_dimensionality == DEFAULT_DIMENSIONS:
        return types.EmbedContentConfig()
    return types.EmbedContentConfig(output_dimensionality=output_dimensionality)


def _handle_api_error(exc: Exception) -> EmbeddingError:
    """Translate Gemini SDK / HTTP errors into clear, actionable guidance."""
    message = str(exc)
    lower = message.lower()

    if any(token in lower for token in ("api_key_invalid", "api key not valid", "401", "unauthenticated")):
        return EmbeddingError(
            "Invalid Gemini API key. Double-check GEMINI_API_KEY in your `.env` file "
            "and make sure you copied the full key from Google AI Studio."
        )
    if any(token in lower for token in ("429", "quota", "resource_exhausted", "rate limit")):
        return EmbeddingError(
            "Free-tier quota or rate limit reached. Wait a minute and try again, "
            "or check your usage in Google AI Studio. This app will never switch to a paid tier."
        )
    if "404" in lower or "not found" in lower:
        return EmbeddingError(
            f"Model '{MODEL_NAME}' was not found for this API key or endpoint. "
            f"Original error: {message}"
        )
    return EmbeddingError(f"Gemini API request failed: {message}")


def _extract_single_vector(response) -> list[float]:
    """Extract the single float vector returned by `embed_content`."""
    if not response or not getattr(response, "embeddings", None):
        raise EmbeddingError("The Gemini API returned no embeddings.")

    values = list(response.embeddings[0].values)
    if not values:
        raise EmbeddingError("The Gemini API returned an empty embedding vector.")
    return [float(x) for x in values]


def generate_text_embedding(
    text: str,
    api_key: Optional[str] = None,
    output_dimensionality: Optional[int] = None,
) -> list[float]:
    """Convert a text string into a single numerical embedding vector.

    Args:
        text: The raw text document or search query.
        api_key: Optional API key override (falls back to GEMINI_API_KEY env var).
        output_dimensionality: Vector length; defaults to `get_embedding_dimensions()`.

    Returns:
        A list of floats representing the text's semantic meaning.
    """
    cleaned_text = text.strip()
    if not cleaned_text:
        raise EmbeddingError("Cannot generate an embedding for empty text.")

    dims = output_dimensionality or get_embedding_dimensions()
    client = create_genai_client(api_key)
    config = _build_embed_config(dims)

    try:
        response = client.models.embed_content(
            model=MODEL_NAME,
            contents=cleaned_text,
            config=config,
        )
    except (genai_errors.APIError, Exception) as exc:
        raise _handle_api_error(exc) from exc

    return _extract_single_vector(response)


def prepare_image_bytes(image_source) -> tuple[bytes, str, Image.Image]:
    """Load, validate, resize, and encode an image as JPEG/PNG bytes for the API.

    Args:
        image_source: A file path (str/Path), bytes, or file-like object.

    Returns:
        Tuple of (image_bytes, mime_type, pil_image).
    """
    if isinstance(image_source, (str, Path)):
        path = Path(image_source)
        if not path.exists():
            raise EmbeddingError(f"Image file not found: {path}")
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
            raise EmbeddingError(
                f"Unsupported image format '{path.suffix}'. Supported formats: {supported}"
            )
        raw_source = str(path)
    elif isinstance(image_source, (bytes, bytearray)):
        raw_source = io.BytesIO(image_source)
    else:
        raw_source = image_source

    try:
        with Image.open(raw_source) as img:
            # Convert to RGB so PNG transparency/palette modes encode cleanly to JPEG.
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGB")
            elif img.mode != "RGB":
                img = img.convert("RGB")

            # Make a copy before thumbnailing so it stays detached from the input stream.
            processed_img = img.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise EmbeddingError(
            "Could not read the image file. Please provide a valid JPG, PNG, WEBP, or BMP image."
        ) from exc

    # Resize very large images while keeping their aspect ratio intact.
    processed_img.thumbnail((MAX_IMAGE_SIDE_PX, MAX_IMAGE_SIDE_PX))

    buffer = io.BytesIO()
    processed_img.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue(), "image/jpeg", processed_img


def generate_image_embedding(
    image_source,
    api_key: Optional[str] = None,
    output_dimensionality: Optional[int] = None,
) -> list[float]:
    """Convert a single image into an embedding vector in the same space as text.

    Using `types.Part.from_bytes(...)` sends the image bytes directly to
    `gemini-embedding-2`, producing one vector per image.
    """
    image_bytes, mime_type, _ = prepare_image_bytes(image_source)
    dims = output_dimensionality or get_embedding_dimensions()
    client = create_genai_client(api_key)
    config = _build_embed_config(dims)

    try:
        response = client.models.embed_content(
            model=MODEL_NAME,
            contents=[
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type=mime_type,
                )
            ],
            config=config,
        )
    except (genai_errors.APIError, Exception) as exc:
        raise _handle_api_error(exc) from exc

    return _extract_single_vector(response)
