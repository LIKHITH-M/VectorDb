# Multimodal Semantic Search Engine

A simple, beginner-friendly local project to help you practically understand **multimodal embeddings**, **vector databases (ChromaDB)**, and **cosine similarity search** using Google's free-tier Gemini API (`gemini-embedding-2`).

No heavy local models are downloaded, and no complex frameworks (LangChain, FastAPI, Docker, RAG, LLMs) are used.

---

## Project Structure

```text
multimodal-search/
├── app.py              # Minimal 4-section Streamlit UI
├── embeddings.py       # Gemini API multimodal embedding generation
├── vector_db.py        # Persistent local ChromaDB operations
├── similarity.py       # Manual NumPy cosine similarity calculator
├── requirements.txt    # Free Python dependencies
├── .env.example        # Template for your GEMINI_API_KEY
├── .gitignore
├── README.md
├── data/
│   ├── texts/          # 36 sample text documents (5 categories)
│   └── images/         # 13 sample images (animals, vehicles, nature, tech, food)
└── chroma_db/          # Persistent local vector database files
```

---

## 1. Obtain and Configure Your Gemini API Key

1. Open [Google AI Studio API Keys](https://aistudio.google.com/apikey) and sign in with a Google account.
2. Click **Create API key** (available on the **free tier**, subject to standard rate limits).
3. Inside `multimodal-search/`, copy `.env.example` to a new file named `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
4. Open `.env` and replace `your_gemini_api_key_here` with your real key:
   ```env
   GEMINI_API_KEY=your_actual_key_here
   EMBEDDING_DIMENSIONS=3072
   ```
5. **Never commit `.env` to Git.** It is already listed in `.gitignore`.

> **Note on `EMBEDDING_DIMENSIONS`:** `gemini-embedding-2` defaults to **3072** dimensions and supports flexible Matryoshka truncation (recommended: `768`, `1536`, or `3072`). Every item in the same ChromaDB collection **must** use the same dimension size. If you change `EMBEDDING_DIMENSIONS` later, delete the contents of `chroma_db/` (except `.gitkeep`) and re-ingest your data.

---

## 2. Installation and Execution (Windows PowerShell)

> **Python Version Tip:** Python **3.11 or 3.12** is recommended because ChromaDB's compiled dependencies have the smoothest wheel support on those versions. (Python 3.14 may hit build errors with older wheels.)

```powershell
# 1. Move into the project folder
cd "c:\Desktop\Projects\VectorDB proj\multimodal-search"

# 2. Create a virtual environment (using Python 3.12 if available)
py -3.12 -m venv .venv

# 3. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 4. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Start the Streamlit app
streamlit run app.py
```

Your browser will open automatically (usually at `http://localhost:8501`).

If PowerShell blocks `Activate.ps1`, run this once in the current terminal session:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

---

## 3. Adding Sample Data & Example Queries

### Sample Texts (Already Included)
`data/texts/` contains **36 text documents** across 5 categories:
- **Animals (8):** golden retriever, tabby cat, African elephants, kingfisher bird, sea turtle, red fox, emperor penguins, galloping horse
- **Vehicles (8):** electric car, road bicycle, high-speed train, rescue helicopter, ocean sailboat, fire truck, passenger airplane, vintage motorcycle
- **Nature (8):** alpine mountain lake, forest waterfall, desert sand dunes, coral reef, autumn forest trail, volcanic eruption, northern lights (aurora), sunflower field
- **Technology (8):** laptop coding, smartphone, robotics arm, data center server racks, VR headset, solar panels, circuit board, camera drone
- **Food (4):** wood-fired Margherita pizza, espresso/cappuccino coffee, Japanese ramen, fresh fruit bowl

Load them all at once in the app under **Add Data → Load Sample Dataset → Load Sample Texts**.

### Sample Images (Already Included)
`data/images/` comes pre-populated with **13 matching photographs** across the 5 categories:
- **Animals (4):** `animals_golden_retriever.jpg`, `animals_tabby_cat.jpg`, `animals_elephants.jpg`, `animals_sea_turtle.jpg`
- **Vehicles (3):** `vehicles_electric_car.jpg`, `vehicles_bicycle.jpg`, `vehicles_helicopter.jpg`
- **Nature (4):** `nature_mountain_lake.jpg`, `nature_forest_waterfall.jpg`, `nature_desert_dunes.jpg`, `nature_northern_lights.jpg`
- **Technology (1):** `technology_laptop_code.jpg`
- **Food (1):** `food_espresso_coffee.jpg`

You can load them all at once via **Add Data → Load Sample Dataset → Load Sample Images**, or add even more photos anytime (see `data/images/HOW_TO_ADD_IMAGES.txt`).

### Example Queries for All 4 Retrieval Methods

| Retrieval Method | Query Input | Filter Setting | What to Look For |
| --- | --- | --- | --- |
| **Text → Text** | `"battery-powered vehicle charging at night"` | `Text Only` | Ranks `vehicles_electric_car.txt` at #1 |
| **Text → Text** | `"green glowing sky over snow and pine trees"` | `Text Only` | Ranks `nature_northern_lights.txt` at #1 |
| **Text → Image** | `"calm mountain lake reflecting pine trees"` | `Images Only` | Retrieves `nature_mountain_lake.jpg` |
| **Text → Image** | `"warm latte art coffee in a cafe"` | `Images Only` | Retrieves `food_espresso_coffee.jpg` |
| **Image → Image** | Upload `animals_golden_retriever.jpg` (or another dog photo) | `Images Only` | Matches `animals_golden_retriever.jpg` / `animals_tabby_cat.jpg` closely |
| **Image → Text** | Upload `technology_laptop_code.jpg` | `Text Only` | Retrieves `technology_laptop_code.txt` and related tech docs |
| **Image → Text** | Upload `food_espresso_coffee.jpg` | `Text Only` | Retrieves `food_espresso_coffee.txt` |

You can also choose **`Both (Text & Images)`** to see text and images ranked side by side in the same result list!

---

## 4. Core Concepts Explained

### How Text and Image Embeddings Are Generated
In `embeddings.py`, we use the official `google-genai` SDK with `gemini-embedding-2`:
- **Text:** `client.models.embed_content(model="gemini-embedding-2", contents=text, config=...)`
- **Image:** Pillow loads and resizes the image (keeping aspect ratio, converting to RGB JPEG bytes), then we pass `types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")` to the **exact same model**.
- Both return **one dense float vector** of the same length (default `3072`).
- Unlike older text-only models, `gemini-embedding-2` does **not** use the legacy `task_type` parameter, and it automatically normalizes truncated vectors when `output_dimensionality < 3072`.

### How ChromaDB Stores and Retrieves Vectors
In `vector_db.py`:
- `chromadb.PersistentClient(path="chroma_db")` saves everything to disk so your data stays intact after restarting Streamlit.
- `embedding_function=None` turns off ChromaDB's default local embedding model (`all-MiniLM-L6-v2`), guaranteeing we **only** store explicit Gemini embeddings.
- `metadata={"hnsw:space": "cosine"}` configures the HNSW index to compare vectors using **cosine distance**.
- Each record stores:
  - A deterministic **SHA-256 ID** (`text_<hash>` or `img_<hash>`) to prevent duplicates.
  - The **embedding vector** (`list[float]`).
  - The **document payload** (original text, or relative file path for images).
  - **Metadata** (`modality`, `title`, `category`, `image_path`, `source`, `model`, `dimensions`, `content_hash`, `created_at`).

### How Cosine Similarity Works
In `similarity.py`, we compute it directly with NumPy:

$$\text{cosine\_similarity}(A, B) = \frac{A \cdot B}{\|A\| \times \|B\|}$$

$$\text{cosine\_distance}(A, B) = 1 - \text{cosine\_similarity}(A, B)$$

- **Cosine similarity** ranges from `-1` (opposite directions) to `0` (unrelated/orthogonal) to `1` (identical direction).
- **Cosine distance** (what ChromaDB returns) ranges from `0` (identical) to `2` (opposite). Lower distance = closer match.
- **Important:** Cosine similarity is a **geometric angle measure**, NOT a confidence score or probability. A score of `0.78` does **not** mean "78% chance of being right".

Use the **Vector Comparison** tab in the app to verify that our manual NumPy calculation matches ChromaDB's returned cosine distance (any tiny `~1e-7` difference is simply `float64` vs `float32` rounding).

### How Metadata Filtering Works
When you filter by **Text Only** or **Images Only**, ChromaDB receives:
```python
collection.query(
    query_embeddings=[query_vector],
    n_results=n_results,
    where={"modality": "image"},  # or "text"
    include=["documents", "metadatas", "distances"],
)
```
ChromaDB restricts candidates to records whose `metadata["modality"]` matches before returning the Top-K nearest items.

### How Cross-Modal Retrieval Works
Traditional keyword search only matches exact words (and cannot search images at all). Because `gemini-embedding-2` is **natively multimodal**, it was trained to map semantically related text and images near each other in the **same vector space**.
- A photo of a dog and the sentence *"a golden retriever chasing a tennis ball"* produce vectors pointing in a very similar direction.
- Therefore, comparing a text query vector against stored image vectors (or vice versa) works identically to comparing two text vectors!

---

## 5. Complete Execution Flow

```mermaid
flowchart TD
    A["Raw Input (Text or Image)"] --> B["embeddings.py: Gemini gemini-embedding-2"]
    B --> C["Single Dense Vector (e.g., 3072 floats)"]
    C --> D["vector_db.py: SHA-256 Duplicate Check"]
    D --> E["ChromaDB PersistentClient (chroma_db/)"]

    Q["Search Query (Text or Image)"] --> QE["embeddings.py: Embed Query (same model & dims)"]
    QE --> QS["vector_db.py: collection.query() with cosine space"]
    E --> QS
    MF["Optional Metadata Filter (modality = text/image)"] --> QS
    QS --> R["Top-K Results: Rank, Content/Image, Cosine Distance, Similarity, Time"]
```

---

## Troubleshooting

- **`GEMINI_API_KEY is not configured`**: Make sure `.env` exists inside `multimodal-search/` (not just `.env.example`).
- **`Invalid Gemini API key`**: Re-copy the key from Google AI Studio without extra spaces or quotes.
- **`Free-tier quota or rate limit reached`**: Wait ~60 seconds before sending more requests.
- **`Dimension mismatch`**: Delete `chroma_db/*` (keep `.gitkeep`) if you changed `EMBEDDING_DIMENSIONS` after already adding records.
- **Image not showing in results**: Ensure the original file still exists inside `data/images/`.
