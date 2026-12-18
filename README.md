# Multimodal Semantic Search Engine

A beginner-friendly application for learning embeddings, vector databases, and similarity search. It converts text and images into embeddings in a shared vector space, stores them in a local persistent vector database, and supports semantic search across modalities:

- **Text → Text**
- **Text → Image**
- **Image → Image**
- **Image → Text**

It also includes a database explorer, metadata filtering, configurable Top-K results, and manual cosine similarity comparison using NumPy.

## Tech Stack

- **Python**
- **Gemini API (`gemini-embedding-2`)**
- **ChromaDB**
- **Streamlit**
- **NumPy**
- **Pillow**
- **python-dotenv**
