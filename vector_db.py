"""
vector_db.py - Persistent local ChromaDB storage for multimodal embeddings.

How ChromaDB is used here:
1. `chromadb.PersistentClient(path=...)` saves data on disk in `chroma_db/`,
   so records survive app restarts.
2. `embedding_function=None` disables ChromaDB's built-in local model so we
   ALWAYS generate and pass Gemini embeddings explicitly.
3. `metadata={"hnsw:space": "cosine"}` tells ChromaDB's HNSW index to measure
   similarity with cosine distance (`1 - cosine_similarity`).
"""

import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import chromadb

# Store ChromaDB data inside the project folder so persistence is easy to inspect.
BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "multimodal_items"


class VectorDBError(Exception):
    """Raised for database errors with a clear explanation."""


def get_collection(
    db_path: Path | str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
):
    """Open (or create) the persistent ChromaDB collection.

    We explicitly set `embedding_function=None` so ChromaDB never downloads
    or runs a default local embedding model.
    """
    path = Path(db_path)
    path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(path))
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=None,
        # Cosine space ensures returned distances equal `1 - cosine_similarity`.
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def compute_content_hash(raw_bytes: bytes) -> str:
    """Create a deterministic SHA-256 hash to detect duplicate text or images."""
    return hashlib.sha256(raw_bytes).hexdigest()


def make_text_id(text: str) -> str:
    """Generate a deterministic ID for a text document (normalizes outer whitespace)."""
    digest = compute_content_hash(text.strip().encode("utf-8"))[:16]
    return f"text_{digest}"


def make_image_id(image_bytes: bytes) -> str:
    """Generate a deterministic ID from raw image bytes to prevent duplicates."""
    digest = compute_content_hash(image_bytes)[:16]
    return f"img_{digest}"


def record_exists(collection, record_id: str) -> bool:
    """Return True if an item with `record_id` is already stored."""
    existing = collection.get(ids=[record_id], include=[])
    return bool(existing and existing.get("ids"))


def add_text_record(
    collection,
    text: str,
    embedding: list[float],
    title: str = "",
    category: str = "uncategorized",
    source: str = "manual",
    model_name: str = "gemini-embedding-2",
) -> tuple[bool, str]:
    """Store a text document and its explicit embedding in ChromaDB.

    Returns:
        (added, record_id_or_message)
        - (True, record_id) if newly inserted
        - (False, record_id) if skipped because an identical record already exists
    """
    cleaned_text = text.strip()
    if not cleaned_text:
        raise VectorDBError("Cannot store empty text.")

    record_id = make_text_id(cleaned_text)
    if record_exists(collection, record_id):
        return False, record_id

    _validate_dimension_consistency(collection, embedding)

    metadata = {
        "modality": "text",
        "title": title.strip() or cleaned_text[:50],
        "category": category.strip() or "uncategorized",
        "source": source,
        "model": model_name,
        "dimensions": len(embedding),
        "content_hash": compute_content_hash(cleaned_text.encode("utf-8")),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    collection.add(
        ids=[record_id],
        embeddings=[embedding],
        # For text records, ChromaDB's `documents` field stores the original text.
        documents=[cleaned_text],
        metadatas=[metadata],
    )
    return True, record_id


def add_image_record(
    collection,
    image_path: str,
    image_bytes: bytes,
    embedding: list[float],
    title: str = "",
    category: str = "uncategorized",
    source: str = "upload",
    model_name: str = "gemini-embedding-2",
) -> tuple[bool, str]:
    """Store an image file path and its explicit embedding in ChromaDB.

    Note: ChromaDB stores the vector embedding and the *path* to the image file
    (not the raw binary image). Keeping the file in `data/images/` lets the UI
    display the image thumbnail when retrieved.
    """
    record_id = make_image_id(image_bytes)
    if record_exists(collection, record_id):
        return False, record_id

    _validate_dimension_consistency(collection, embedding)

    metadata = {
        "modality": "image",
        "title": title.strip() or Path(image_path).name,
        "category": category.strip() or "uncategorized",
        "image_path": str(image_path),
        "source": source,
        "model": model_name,
        "dimensions": len(embedding),
        "content_hash": compute_content_hash(image_bytes),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    collection.add(
        ids=[record_id],
        embeddings=[embedding],
        # Store the image path in `documents` so every record has a readable payload.
        documents=[str(image_path)],
        metadatas=[metadata],
    )
    return True, record_id


def _validate_dimension_consistency(collection, new_embedding: list[float]) -> None:
    """Ensure a new vector matches the dimension of vectors already in the DB."""
    if collection.count() == 0:
        return

    sample = collection.get(limit=1, include=["embeddings"])
    existing_embeddings = sample.get("embeddings")
    if existing_embeddings is None or len(existing_embeddings) == 0:
        return

    existing_dim = len(existing_embeddings[0])
    new_dim = len(new_embedding)
    if existing_dim != new_dim:
        raise VectorDBError(
            f"Dimension mismatch! Existing records have {existing_dim} dimensions, "
            f"but the new embedding has {new_dim}. All records in a collection "
            "must use the same embedding dimensions."
        )


def search_similar(
    collection,
    query_embedding: list[float],
    top_k: int = 5,
    modality_filter: Optional[str] = None,
) -> tuple[list[dict], float]:
    """Query ChromaDB for the Top-K nearest vectors using cosine distance.

    Args:
        collection: The ChromaDB collection to search.
        query_embedding: Explicit query vector from Gemini.
        top_k: Maximum number of results to return.
        modality_filter: None/"both" for all items, "text", or "image".

    Returns:
        (results, elapsed_ms) where each result dict contains:
        rank, id, document, metadata, cosine_distance, cosine_similarity.
    """
    total_count = collection.count()
    if total_count == 0:
        return [], 0.0

    # Validate query dimension against stored vectors before querying.
    _validate_dimension_consistency(collection, query_embedding)

    where_clause = None
    if modality_filter in ("text", "image"):
        where_clause = {"modality": modality_filter}

    # If filtering by modality, cap `n_results` to the number of matching items
    # so ChromaDB doesn't raise or over-request results.
    if where_clause is not None:
        matching = collection.get(where=where_clause, include=[])
        available = len(matching.get("ids", []))
        if available == 0:
            return [], 0.0
        n_results = min(top_k, available)
    else:
        n_results = min(top_k, total_count)

    start_time = time.perf_counter()
    raw_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    ids = raw_results.get("ids", [[]])[0]
    documents = raw_results.get("documents", [[]])[0]
    metadatas = raw_results.get("metadatas", [[]])[0]
    distances = raw_results.get("distances", [[]])[0]

    formatted = []
    for rank, (record_id, doc, meta, dist) in enumerate(
        zip(ids, documents, metadatas, distances), start=1
    ):
        distance = float(dist)
        formatted.append(
            {
                "rank": rank,
                "id": record_id,
                "document": doc,
                "metadata": meta or {},
                "cosine_distance": distance,
                # ChromaDB cosine distance is defined as 1 - cosine_similarity.
                "cosine_similarity": 1.0 - distance,
            }
        )

    return formatted, elapsed_ms


def get_all_records(collection, include_embeddings: bool = True) -> list[dict]:
    """Retrieve all stored records from ChromaDB for exploring or comparing."""
    if collection.count() == 0:
        return []

    include = ["documents", "metadatas"]
    if include_embeddings:
        include.append("embeddings")

    raw = collection.get(include=include)
    ids = raw.get("ids", [])
    documents = raw.get("documents", [])
    metadatas = raw.get("metadatas", [])
    embeddings = raw.get("embeddings")

    records = []
    for idx, record_id in enumerate(ids):
        vector = None
        if include_embeddings and embeddings is not None and len(embeddings) > idx:
            vector = [float(x) for x in embeddings[idx]]

        records.append(
            {
                "id": record_id,
                "document": documents[idx] if documents else "",
                "metadata": metadatas[idx] if metadatas else {},
                "embedding": vector,
            }
        )

    # Sort deterministically by creation time (newest first) then ID.
    records.sort(
        key=lambda r: (r["metadata"].get("created_at", ""), r["id"]),
        reverse=True,
    )
    return records


def delete_record(collection, record_id: str) -> None:
    """Delete a single record from ChromaDB by its unique ID."""
    collection.delete(ids=[record_id])


def query_pair_distance_from_chromadb(
    collection,
    embedding_a: list[float],
    target_id: str,
) -> Optional[float]:
    """Ask ChromaDB for the cosine distance between `embedding_a` and `target_id`.

    This lets us directly compare ChromaDB's internal cosine distance with our
    manual NumPy calculation in `similarity.py`.
    """
    if collection.count() == 0:
        return None

    # Fetch all items so we are guaranteed to find `target_id` even if it ranks low.
    raw = collection.query(
        query_embeddings=[embedding_a],
        n_results=collection.count(),
        include=["distances"],
    )
    ids = raw.get("ids", [[]])[0]
    distances = raw.get("distances", [[]])[0]

    for rec_id, dist in zip(ids, distances):
        if rec_id == target_id:
            return float(dist)
    return None
