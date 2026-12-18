"""
app.py - Minimal Streamlit UI for the Multimodal Semantic Search Engine.

Four sections designed for hands-on learning:
1. Add Data          -> Embed text or images and persist them in ChromaDB.
2. Search            -> Run all 4 retrieval modes (T->T, T->I, I->I, I->T).
3. Database Explorer -> Inspect stored records, metadata, and raw vectors.
4. Vector Comparison -> Compute cosine similarity manually with NumPy and
                        verify it against ChromaDB's returned cosine distance.
"""

import re
import time
from pathlib import Path

import streamlit as st
from PIL import Image

from embeddings import (
    MODEL_NAME,
    SUPPORTED_IMAGE_EXTENSIONS,
    EmbeddingError,
    generate_image_embedding,
    generate_text_embedding,
    get_embedding_dimensions,
    prepare_image_bytes,
)
from similarity import explain_cosine_similarity
from vector_db import (
    BASE_DIR,
    CHROMA_DIR,
    COLLECTION_NAME,
    VectorDBError,
    add_image_record,
    add_text_record,
    compute_content_hash,
    delete_record,
    get_all_records,
    get_collection,
    query_pair_distance_from_chromadb,
    search_similar,
)

DATA_TEXTS_DIR = BASE_DIR / "data" / "texts"
DATA_IMAGES_DIR = BASE_DIR / "data" / "images"
DATA_TEXTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def sanitize_filename(filename: str) -> str:
    """Strip unsafe characters from uploaded filenames before saving locally."""
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(filename).stem).strip("_") or "image"
    suffix = Path(filename).suffix.lower()
    return f"{stem}{suffix}"


def format_vector_preview(vector: list[float], count: int = 10) -> str:
    """Format the first `count` floats of a vector for readable display."""
    rounded = [f"{val:.6f}" for val in vector[:count]]
    return "[" + ", ".join(rounded) + (", ...]" if len(vector) > count else "]")


def show_embedding_preview(vector: list[float], label: str = "Generated Embedding") -> None:
    """Display vector dimensions and the first 10 numerical values."""
    with st.expander(f"{label} ({len(vector)} dimensions)", expanded=True):
        st.write(f"**Model:** `{MODEL_NAME}` | **Dimensions:** `{len(vector)}`")
        st.code(format_vector_preview(vector, 10), language="text")
        st.caption(
            "These first 10 numbers (out of "
            f"{len(vector)}) are part of the dense vector that captures semantic meaning."
        )


def infer_category_from_filename(filename: str) -> str:
    """Best-effort category helper for sample files like `animals_golden_retriever.txt`."""
    parts = Path(filename).stem.split("_", 1)
    if len(parts) == 2 and parts[0].lower() in {"animals", "vehicles", "nature", "technology", "food"}:
        return parts[0].lower()
    return "sample"


def resolve_image_path(stored_path: str) -> Path:
    """Resolve stored image paths cleanly whether relative or absolute."""
    path = Path(stored_path)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def render_add_data_section(collection) -> None:
    """Section 1: Add text documents, load sample texts, or upload images."""
    st.header("Add Data")
    st.write(
        "Convert raw text or images into numerical embeddings using "
        f"`{MODEL_NAME}` and store them persistently in ChromaDB."
    )

    tab_text, tab_image, tab_samples = st.tabs(
        ["Add Text", "Add Image", "Load Sample Dataset"]
    )

    with tab_text:
        with st.form("add_text_form", clear_on_submit=False):
            title = st.text_input("Title (optional)", placeholder="e.g., Golden Retriever")
            category = st.text_input("Category (optional)", value="general")
            text_input = st.text_area(
                "Text Content",
                height=140,
                placeholder="Enter a short description, sentence, or document to embed...",
            )
            submit_text = st.form_submit_button("Generate Embedding & Store Text")

        if submit_text:
            if not text_input.strip():
                st.warning("Please enter some text before submitting.")
            else:
                try:
                    with st.spinner("Calling Gemini API to generate text embedding..."):
                        vector = generate_text_embedding(text_input)
                    added, record_id = add_text_record(
                        collection=collection,
                        text=text_input,
                        embedding=vector,
                        title=title,
                        category=category,
                        source="manual",
                        model_name=MODEL_NAME,
                    )
                    if added:
                        st.success(f"Stored text record with ID `{record_id}`.")
                        show_embedding_preview(vector, "Text Embedding Preview")
                    else:
                        st.info(
                            f"Duplicate skipped: identical text already exists in ChromaDB "
                            f"(ID: `{record_id}`)."
                        )
                except (EmbeddingError, VectorDBError) as exc:
                    st.error(str(exc))

    with tab_image:
        st.write(
            "Supported formats: "
            + ", ".join(sorted(ext.lstrip(".").upper() for ext in SUPPORTED_IMAGE_EXTENSIONS))
        )
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=[ext.lstrip(".") for ext in sorted(SUPPORTED_IMAGE_EXTENSIONS)],
            key="add_image_uploader",
        )
        img_title = st.text_input("Image Title (optional)", key="add_image_title")
        img_category = st.text_input("Image Category (optional)", value="general", key="add_image_cat")

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            try:
                _, _, preview_img = prepare_image_bytes(raw_bytes)
                st.image(preview_img, caption=uploaded_file.name, width=320)
            except EmbeddingError as exc:
                st.error(str(exc))
                return

            if st.button("Generate Embedding & Store Image", key="store_image_btn"):
                try:
                    with st.spinner("Calling Gemini API to generate image embedding..."):
                        vector = generate_image_embedding(raw_bytes)

                    short_hash = compute_content_hash(raw_bytes)[:8]
                    safe_name = sanitize_filename(uploaded_file.name)
                    save_path = DATA_IMAGES_DIR / f"{short_hash}_{safe_name}"
                    relative_path = str(save_path.relative_to(BASE_DIR))

                    added, record_id = add_image_record(
                        collection=collection,
                        image_path=relative_path,
                        image_bytes=raw_bytes,
                        embedding=vector,
                        title=img_title or Path(uploaded_file.name).stem,
                        category=img_category,
                        source="upload",
                        model_name=MODEL_NAME,
                    )
                    if added:
                        # Save to disk only after DB insertion succeeds so duplicates aren't duplicated on disk.
                        save_path.write_bytes(raw_bytes)
                        st.success(
                            f"Stored image record `{record_id}` and saved file to `{relative_path}`."
                        )
                        show_embedding_preview(vector, "Image Embedding Preview")
                    else:
                        st.info(
                            f"Duplicate skipped: identical image already exists in ChromaDB "
                            f"(ID: `{record_id}`)."
                        )
                except (EmbeddingError, VectorDBError) as exc:
                    st.error(str(exc))

    with tab_samples:
        sample_texts = sorted(DATA_TEXTS_DIR.glob("*.txt"))
        sample_images = sorted(
            p for p in DATA_IMAGES_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )

        st.write(
            f"Found **{len(sample_texts)}** `.txt` file(s) in `data/texts/` and "
            f"**{len(sample_images)}** image file(s) in `data/images/`."
        )
        st.caption(
            "Duplicates are automatically skipped, so it is safe to click these buttons again "
            "after adding new sample files. Note: Free-tier rate limits apply, so a short pause "
            "is added between API calls."
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Load Sample Texts", disabled=len(sample_texts) == 0):
                added_count = 0
                skipped_count = 0
                progress = st.progress(0.0, text="Embedding sample texts...")
                try:
                    for idx, path in enumerate(sample_texts, start=1):
                        content = path.read_text(encoding="utf-8").strip()
                        if not content:
                            continue
                        vector = generate_text_embedding(content)
                        title = path.stem.replace("_", " ").title()
                        category = infer_category_from_filename(path.name)
                        added, _ = add_text_record(
                            collection=collection,
                            text=content,
                            embedding=vector,
                            title=title,
                            category=category,
                            source=str(path.relative_to(BASE_DIR)),
                            model_name=MODEL_NAME,
                        )
                        if added:
                            added_count += 1
                            time.sleep(0.15)
                        else:
                            skipped_count += 1
                        progress.progress(idx / len(sample_texts), text=f"Processed {path.name}")
                    st.success(f"Done! Added {added_count} new text(s), skipped {skipped_count} duplicate(s).")
                except (EmbeddingError, VectorDBError) as exc:
                    st.error(str(exc))

        with col2:
            if st.button("Load Sample Images", disabled=len(sample_images) == 0):
                added_count = 0
                skipped_count = 0
                progress = st.progress(0.0, text="Embedding sample images...")
                try:
                    for idx, path in enumerate(sample_images, start=1):
                        raw_bytes = path.read_bytes()
                        vector = generate_image_embedding(raw_bytes)
                        title = path.stem.replace("_", " ").title()
                        category = infer_category_from_filename(path.name)
                        relative_path = str(path.relative_to(BASE_DIR))
                        added, _ = add_image_record(
                            collection=collection,
                            image_path=relative_path,
                            image_bytes=raw_bytes,
                            embedding=vector,
                            title=title,
                            category=category,
                            source="data/images",
                            model_name=MODEL_NAME,
                        )
                        if added:
                            added_count += 1
                            time.sleep(0.15)
                        else:
                            skipped_count += 1
                        progress.progress(idx / len(sample_images), text=f"Processed {path.name}")
                    st.success(f"Done! Added {added_count} new image(s), skipped {skipped_count} duplicate(s).")
                except (EmbeddingError, VectorDBError) as exc:
                    st.error(str(exc))


def render_search_section(collection) -> None:
    """Section 2: Semantic search across all four cross-modal combinations."""
    st.header("Search")
    st.write(
        "Supports **Text-to-Text**, **Text-to-Image**, **Image-to-Image**, and "
        "**Image-to-Text** retrieval in one shared vector space."
    )

    if collection.count() == 0:
        st.info("Your database is empty. Add text or image data first in the **Add Data** tab.")
        return

    col_mode, col_filter, col_k = st.columns([2, 2, 1])
    with col_mode:
        query_mode = st.radio(
            "Query Type",
            ["Text Query", "Image Query"],
            horizontal=True,
        )
    with col_filter:
        filter_label = st.selectbox(
            "Filter Results By",
            ["Both (Text & Images)", "Text Only", "Images Only"],
        )
        filter_map = {
            "Both (Text & Images)": None,
            "Text Only": "text",
            "Images Only": "image",
        }
        modality_filter = filter_map[filter_label]
    with col_k:
        max_k = min(20, max(1, collection.count()))
        top_k = st.number_input("Top-K", min_value=1, max_value=max_k, value=min(5, max_k), step=1)

    query_text = ""
    query_image_bytes = None

    if query_mode == "Text Query":
        query_text = st.text_input(
            "Enter your semantic search query",
            placeholder="e.g., electric car charging, forest waterfall, loyal pet dog...",
        )
    else:
        uploaded_query = st.file_uploader(
            "Upload a query image",
            type=[ext.lstrip(".") for ext in sorted(SUPPORTED_IMAGE_EXTENSIONS)],
            key="search_image_uploader",
        )
        if uploaded_query is not None:
            query_image_bytes = uploaded_query.getvalue()
            try:
                _, _, preview_img = prepare_image_bytes(query_image_bytes)
                st.image(preview_img, caption=f"Query Image: {uploaded_query.name}", width=240)
            except EmbeddingError as exc:
                st.error(str(exc))
                query_image_bytes = None

    if st.button("Search", type="primary"):
        try:
            if query_mode == "Text Query":
                if not query_text.strip():
                    st.warning("Please enter a search query.")
                    return
                with st.spinner("Embedding text query and searching ChromaDB..."):
                    embed_start = time.perf_counter()
                    query_vector = generate_text_embedding(query_text)
                    embed_ms = (time.perf_counter() - embed_start) * 1000.0
            else:
                if query_image_bytes is None:
                    st.warning("Please upload a valid query image.")
                    return
                with st.spinner("Embedding image query and searching ChromaDB..."):
                    embed_start = time.perf_counter()
                    query_vector = generate_image_embedding(query_image_bytes)
                    embed_ms = (time.perf_counter() - embed_start) * 1000.0

            results, db_ms = search_similar(
                collection=collection,
                query_embedding=query_vector,
                top_k=int(top_k),
                modality_filter=modality_filter,
            )
        except (EmbeddingError, VectorDBError) as exc:
            st.error(str(exc))
            return

        show_embedding_preview(query_vector, "Query Embedding Vector")

        st.caption(
            f"Timing — Query embedding: `{embed_ms:.1f} ms` | "
            f"ChromaDB retrieval: `{db_ms:.2f} ms` | "
            "Note: Cosine similarity ranges from -1 to 1 and measures vector angle, "
            "NOT a confidence probability."
        )

        if not results:
            st.warning(
                "No matching results found for the selected filter. "
                "Try switching 'Filter Results By' to 'Both' or adding data of that modality."
            )
            return

        st.subheader(f"Top {len(results)} Result(s)")
        for item in results:
            meta = item["metadata"]
            modality = meta.get("modality", "unknown")
            title = meta.get("title", item["id"])
            category = meta.get("category", "uncategorized")

            with st.container(border=True):
                left, right = st.columns([3, 1])
                with left:
                    st.markdown(
                        f"**Rank #{item['rank']}** — {title}  "
                        f"(`{modality}` | category: `{category}` | ID: `{item['id']}`)"
                    )
                    if modality == "text":
                        st.write(item["document"])
                    elif modality == "image":
                        img_path = resolve_image_path(meta.get("image_path", item["document"]))
                        if img_path.exists():
                            with Image.open(img_path) as img:
                                st.image(img.copy(), caption=str(meta.get("image_path", img_path)), width=260)
                        else:
                            st.warning(f"Image file not found on disk: `{img_path}`")
                with right:
                    st.metric("Cosine Similarity", f"{item['cosine_similarity']:.4f}")
                    st.metric("Cosine Distance", f"{item['cosine_distance']:.4f}")


def render_explorer_section(collection) -> None:
    """Section 3: Inspect stored records, metadata, vectors, and delete items."""
    st.header("Database Explorer")

    records = get_all_records(collection, include_embeddings=True)
    if not records:
        st.info("No records stored yet. Add text or images in the **Add Data** tab.")
        return

    text_count = sum(1 for r in records if r["metadata"].get("modality") == "text")
    image_count = sum(1 for r in records if r["metadata"].get("modality") == "image")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", len(records))
    c2.metric("Text Records", text_count)
    c3.metric("Image Records", image_count)

    filter_choice = st.radio(
        "Show",
        ["All", "Text Only", "Images Only"],
        horizontal=True,
        key="explorer_filter",
    )
    if filter_choice == "Text Only":
        records = [r for r in records if r["metadata"].get("modality") == "text"]
    elif filter_choice == "Images Only":
        records = [r for r in records if r["metadata"].get("modality") == "image"]

    for rec in records:
        meta = rec["metadata"]
        modality = meta.get("modality", "unknown")
        title = meta.get("title", rec["id"])
        dims = len(rec["embedding"]) if rec["embedding"] is not None else meta.get("dimensions", "?")

        with st.expander(f"[{modality.upper()}] {title} — `{rec['id']}`"):
            col_content, col_meta = st.columns([2, 1])
            with col_content:
                if modality == "text":
                    st.write(rec["document"])
                elif modality == "image":
                    img_path = resolve_image_path(meta.get("image_path", rec["document"]))
                    if img_path.exists():
                        with Image.open(img_path) as img:
                            st.image(img.copy(), caption=str(meta.get("image_path", img_path)), width=240)
                    else:
                        st.warning(f"Image file missing: `{img_path}`")

                if rec["embedding"] is not None:
                    st.write(f"**Embedding ({dims} dimensions) — first 10 values:**")
                    st.code(format_vector_preview(rec["embedding"], 10), language="text")

            with col_meta:
                st.write("**Metadata**")
                st.json(meta)
                if st.button("Delete from ChromaDB", key=f"del_{rec['id']}"):
                    delete_record(collection, rec["id"])
                    st.success(f"Deleted `{rec['id']}` from ChromaDB.")
                    st.rerun()


def render_comparison_section(collection) -> None:
    """Section 4: Manual NumPy cosine similarity vs. ChromaDB cosine distance."""
    st.header("Vector Comparison")
    st.write(
        "Select two stored records to compute cosine similarity **manually with NumPy** "
        "and compare the result against ChromaDB's returned cosine distance."
    )
    st.latex(r"\text{cosine\_similarity}(A, B) = \frac{A \cdot B}{\|A\| \times \|B\|}")
    st.latex(r"\text{cosine\_distance}(A, B) = 1 - \text{cosine\_similarity}(A, B)")

    records = get_all_records(collection, include_embeddings=True)
    if len(records) < 2:
        st.info("Add at least **2 records** to compare their embeddings manually.")
        return

    labels = {
        rec["id"]: f"[{rec['metadata'].get('modality', '?').upper()}] {rec['metadata'].get('title', rec['id'])} ({rec['id']})"
        for rec in records
    }
    id_list = [rec["id"] for rec in records]
    record_by_id = {rec["id"]: rec for rec in records}

    col_a, col_b = st.columns(2)
    with col_a:
        id_a = st.selectbox("Vector A", id_list, index=0, format_func=lambda i: labels[i])
    with col_b:
        id_b = st.selectbox("Vector B", id_list, index=1, format_func=lambda i: labels[i])

    if st.button("Compare Vectors", type="primary"):
        rec_a = record_by_id[id_a]
        rec_b = record_by_id[id_b]

        try:
            details = explain_cosine_similarity(rec_a["embedding"], rec_b["embedding"])
        except ValueError as exc:
            st.error(str(exc))
            return

        chroma_distance = query_pair_distance_from_chromadb(collection, rec_a["embedding"], id_b)
        manual_dist = details["cosine_distance"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Manual Cosine Similarity", f"{details['cosine_similarity']:.6f}")
        m2.metric("Manual Cosine Distance", f"{manual_dist:.6f}")
        m3.metric(
            "ChromaDB Cosine Distance",
            f"{chroma_distance:.6f}" if chroma_distance is not None else "N/A",
        )

        if chroma_distance is not None:
            diff = abs(manual_dist - chroma_distance)
            st.success(
                f"Difference between manual NumPy distance and ChromaDB distance: `{diff:.8f}` "
                "(tiny differences come from float32 vs float64 precision)."
            )

        st.subheader("Step-by-Step Calculation")
        st.write(f"- **Dimensions compared:** `{details['dimensions']}`")
        st.write(f"- **Dot product (`A · B`):** `{details['dot_product']:.6f}`")
        st.write(f"- **L2 norm `||A||`:** `{details['norm_a']:.6f}`")
        st.write(f"- **L2 norm `||B||`:** `{details['norm_b']:.6f}`")
        st.write(f"- **Angle between vectors:** `{details['angle_degrees']:.2f}°`")

        st.write("**First 10 values of each vector & their element-wise product:**")
        st.code(
            f"A[:10]     = {format_vector_preview(rec_a['embedding'], 10)}\n"
            f"B[:10]     = {format_vector_preview(rec_b['embedding'], 10)}\n"
            f"(A*B)[:10] = {format_vector_preview(details['elementwise_products_preview'], 10)}",
            language="text",
        )
        st.caption(
            "Reminder: A cosine similarity of `0.85` does NOT mean '85% confidence'. "
            "It means the two vectors point in a very similar direction in semantic space."
        )


def main() -> None:
    st.set_page_config(
        page_title="Multimodal Semantic Search Engine",
        page_icon="🔎",
        layout="wide",
    )

    st.title("Multimodal Semantic Search Engine")
    st.caption(
        "A beginner-friendly sandbox for learning embeddings (`gemini-embedding-2`), "
        "persistent vector storage (`ChromaDB`), and cosine similarity search."
    )

    try:
        collection = get_collection()
    except Exception as exc:
        st.error(f"Could not initialize ChromaDB at `{CHROMA_DIR}`: {exc}")
        st.stop()

    with st.sidebar:
        st.subheader("Status")
        st.write(f"**Model:** `{MODEL_NAME}`")
        try:
            configured_dims = get_embedding_dimensions()
            st.write(f"**Dimensions:** `{configured_dims}`")
        except EmbeddingError as exc:
            st.warning(str(exc))
        st.write(f"**Collection:** `{COLLECTION_NAME}`")
        st.write(f"**Stored items:** `{collection.count()}`")
        st.write(f"**Storage path:** `{CHROMA_DIR.name}/`")
        st.divider()
        st.caption(
            "Uses free-tier Gemini API only. Never downloads local embedding models."
        )

    section = st.sidebar.radio(
        "Navigate",
        ["Add Data", "Search", "Database Explorer", "Vector Comparison"],
    )

    if section == "Add Data":
        render_add_data_section(collection)
    elif section == "Search":
        render_search_section(collection)
    elif section == "Database Explorer":
        render_explorer_section(collection)
    elif section == "Vector Comparison":
        render_comparison_section(collection)


if __name__ == "__main__":
    main()
