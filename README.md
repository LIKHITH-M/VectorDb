# Multimodal Semantic Search Engine

A hands-on, beginner-friendly **Multimodal Semantic Search Engine** built to practically explore how **embedding models**, **vector databases**, and **cosine similarity search** work together across text and images.

Instead of matching exact keywords, the application converts both text documents and images into dense numerical vectors inside the **same shared vector space**, stores them persistently on disk, and retrieves semantically similar items regardless of modality.

---

## What This Project Does

- **Four Cross-Modal Retrieval Modes:**
  - **Text → Text:** Find semantically related documents from a text query.
  - **Text → Image:** Find matching images using a natural language description.
  - **Image → Image:** Find visually and semantically similar images from an uploaded image.
  - **Image → Text:** Find relevant text descriptions from an uploaded image.
- **Interactive Four-Section UI:**
  - **Add Data:** Embed and store custom text, uploaded images, or the pre-populated sample dataset.
  - **Search:** Query with text or images, filter by modality (`Both`, `Text Only`, `Images Only`), configure `Top-K`, and inspect cosine distance, cosine similarity, and retrieval latency.
  - **Database Explorer:** Inspect stored records, metadata, embedding dimensions, the first 10 vector values, and delete records from ChromaDB.
  - **Vector Comparison:** Select any two stored embeddings, compute cosine similarity **manually with NumPy**, trace every intermediate mathematical step, and verify the result against ChromaDB's returned cosine distance.
- **Pre-Populated Sample Dataset (49 Items Across 5 Categories):**
  - **36 text documents (`data/texts/`):**
    - *Animals (8):* golden retriever, tabby cat, African elephants, kingfisher, sea turtle, red fox, emperor penguins, galloping horse
    - *Vehicles (8):* electric car, road bicycle, high-speed train, rescue helicopter, sailboat, fire truck, passenger airplane, vintage motorcycle
    - *Nature (8):* alpine mountain lake, forest waterfall, desert sand dunes, coral reef, autumn forest, volcanic eruption, northern lights, sunflower field
    - *Technology (8):* laptop coding, smartphone, robotics arm, server racks, VR headset, solar panels, circuit board, camera drone
    - *Food (4):* wood-fired Margherita pizza, espresso/cappuccino coffee, Japanese ramen, fresh fruit bowl
  - **13 matching photographs (`data/images/`):**
    - *Animals (4):* golden retriever, tabby cat, elephants, sea turtle
    - *Vehicles (3):* electric car, bicycle, helicopter
    - *Nature (4):* mountain lake, forest waterfall, desert dunes, northern lights
    - *Technology (1):* laptop code
    - *Food (1):* espresso coffee

---

## Tech Stack

| Technology | Role in This Project |
| --- | --- |
| **Python 3.12** | Core programming language and runtime. |
| **Gemini API (`gemini-embedding-2`)** via `google-genai` | Natively multimodal embedding model that maps both text and images into the same 3072-dimensional vector space (configurable via Matryoshka truncation from 128 to 3072 dimensions). |
| **ChromaDB** (`PersistentClient`) | Embedded local vector database storing explicit vectors, documents/paths, and metadata on disk in `chroma_db/` with an HNSW index configured for cosine distance. |
| **Streamlit** | Lightweight web UI providing the four interactive sections (**Add Data**, **Search**, **Database Explorer**, **Vector Comparison**). |
| **NumPy** | Manual vector math (dot product, L2 norms, angle calculation, and element-wise products) to verify similarity scores independently of ChromaDB. |
| **Pillow** | Image validation, RGB conversion, aspect-ratio-preserving resizing (max 1024 px side), and JPEG encoding before sending image bytes to the Gemini API. |
| **python-dotenv** | Loads `GEMINI_API_KEY` and optional `EMBEDDING_DIMENSIONS` from environment configuration into Python. |

---

## Project Architecture

```text
multimodal-search/
├── app.py              # Streamlit UI (Add Data, Search, Explorer, Comparison)
├── embeddings.py       # Gemini gemini-embedding-2 calls & Pillow image preprocessing
├── vector_db.py        # Persistent ChromaDB storage, deduplication, filtering, querying
├── similarity.py       # Manual NumPy cosine similarity & step-by-step math breakdown
├── requirements.txt    # Python dependencies
├── data/
│   ├── texts/          # 36 sample .txt documents
│   └── images/         # 13 sample .jpg photographs
└── chroma_db/          # Local persistent ChromaDB storage files
```

---

## How It Works

### 1. Multimodal Embedding Generation (`embeddings.py`)

Both text and images are sent to the **same** `gemini-embedding-2` model using the official `google-genai` SDK (`client.models.embed_content`):

- **Text inputs** are passed as strings directly to the model.
- **Image inputs** are validated and converted to RGB JPEG bytes with Pillow (resized up to 1024 px on the longest side) and passed via `types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")`.
- Each call produces **one dense float vector** of identical length (default `3072`).
- Unlike older text-only embedding models, `gemini-embedding-2` does **not** use the legacy `task_type` parameter, and it automatically normalizes truncated vectors when `output_dimensionality < 3072`.
- All items in a single ChromaDB collection must share the exact same vector dimensionality so distances remain mathematically comparable.

### 2. Persistent Vector Storage & Deduplication (`vector_db.py`)

ChromaDB runs **embedded inside the Python process** via `chromadb.PersistentClient(path="chroma_db")` — no external server or container is required, and all records persist on disk across restarts.

- **Explicit Embeddings Only:** The collection is initialized with `embedding_function=None`, disabling ChromaDB's built-in local model so only vectors generated by `gemini-embedding-2` are stored and queried.
- **Cosine Distance Space:** The collection is created with `metadata={"hnsw:space": "cosine"}`, configuring the HNSW index so every returned distance equals `1 - cosine_similarity`.
- **Duplicate Prevention:** Each record gets a deterministic SHA-256 ID (`text_<hash>` or `img_<hash>`). Re-ingesting identical text or image bytes skips the insert instead of duplicating entries.
- **Dimension Consistency Check:** Before inserting or querying, vector length is verified against existing records in the collection.
- **Stored Fields per Record:**
  - `id`: Deterministic content hash ID
  - `embedding`: Dense float vector (e.g., 3072 values)
  - `document`: Original text string (for text) or relative file path (for images)
  - `metadata`: `modality`, `title`, `category`, `image_path` (images only), `source`, `model`, `dimensions`, `content_hash`, and `created_at`

### 3. Cross-Modal Semantic Search

Because `gemini-embedding-2` was trained natively across modalities, semantically related text and images map to nearby directions in the **same vector space**:

- A photo of a mountain lake and the sentence *"A crystal-clear alpine lake reflecting snow-capped granite mountains"* produce vectors pointing in a very similar direction.
- During search, the query (whether text or image) is embedded with the exact same model and passed to `collection.query(query_embeddings=[query_vector], ...)`.
- **Metadata Filtering:** Choosing `Text Only` or `Images Only` applies a ChromaDB `where` filter (`{"modality": "text"}` or `{"modality": "image"}`), restricting candidates before returning the Top-K nearest neighbors.
- Choosing `Both` ranks text and image records together in a single unified result list.

### 4. Cosine Similarity & Distance (`similarity.py`)

ChromaDB uses **cosine distance**, while the UI displays both cosine distance and cosine similarity:

$$\text{cosine\_similarity}(A, B) = \frac{A \cdot B}{\|A\| \times \|B\|}$$

$$\text{cosine\_distance}(A, B) = 1 - \text{cosine\_similarity}(A, B)$$

- **Cosine similarity** ranges from `-1` (opposite direction) to `0` (orthogonal/unrelated) to `1` (identical direction).
- **Cosine distance** ranges from `0` (identical) to `2` (opposite); lower distance means a closer semantic match.
- **Not a probability:** Cosine similarity measures the geometric **angle** between vectors — a score of `0.80` does **not** mean "80% confidence."
- The **Vector Comparison** section computes the dot product, L2 norms, angle in degrees, and first 10 element-wise products manually with NumPy and compares the resulting cosine distance against ChromaDB's returned distance (any tiny `~1e-7` difference is due to `float64` vs `float32` precision).

### 5. Complete Execution Flow

```mermaid
flowchart TD
    A["Raw Input (Text or Image)"] --> B["embeddings.py: Pillow preprocess + Gemini gemini-embedding-2"]
    B --> C["Dense Vector (3072 floats by default)"]
    C --> D["vector_db.py: SHA-256 Deduplication & Dimension Check"]
    D --> E["ChromaDB PersistentClient (chroma_db/)"]

    Q["Search Query (Text or Image)"] --> QE["embeddings.py: Embed Query (same model & dimensions)"]
    QE --> QS["vector_db.py: HNSW Cosine Query"]
    E --> QS
    MF["Optional Metadata Filter (modality = text / image)"] --> QS
    QS --> R["Top-K Results: Rank, Content/Image, Distance, Similarity, Latency"]
```

---

## Example Cross-Modal Queries to Try

| Mode | Query Input | Filter | Expected Top Match |
| --- | --- | --- | --- |
| **Text → Text** | `"battery-powered vehicle charging at night"` | `Text Only` | `vehicles_electric_car.txt` |
| **Text → Text** | `"green glowing sky over snow and pine trees"` | `Text Only` | `nature_northern_lights.txt` |
| **Text → Image** | `"calm lake reflecting snowy mountains"` | `Images Only` | `nature_mountain_lake.jpg` |
| **Text → Image** | `"warm latte art coffee in a cafe"` | `Images Only` | `food_espresso_coffee.jpg` |
| **Image → Image** | Upload `animals_golden_retriever.jpg` | `Images Only` | `animals_golden_retriever.jpg`, `animals_tabby_cat.jpg` |
| **Image → Text** | Upload `technology_laptop_code.jpg` | `Text Only` | `technology_laptop_code.txt` |
| **Image → Text** | Upload `food_espresso_coffee.jpg` | `Text Only` | `food_espresso_coffee.txt` |

---

## Quick Start

```powershell
# Activate virtual environment and install dependencies
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Set GEMINI_API_KEY in .env (from Google AI Studio), then run:
streamlit run app.py
```

Inside the app, open **Add Data → Load Sample Dataset** to embed the sample texts and images into `chroma_db/`, then explore **Search**, **Database Explorer**, and **Vector Comparison**.
