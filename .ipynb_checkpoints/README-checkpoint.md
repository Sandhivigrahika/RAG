# RAG — Retrieval-Augmented Generation for PDF Q&A

A retrieval-augmented generation pipeline that answers questions about a PDF document by grounding an LLM's response in relevant passages retrieved from the document itself, rather than relying on the model's parametric knowledge.

The demo document is the Neural Collaborative Filtering paper (`ncfpaper.pdf`), so the system can be asked technical questions about NCF and will answer from the paper's actual contents.

## Why RAG

An LLM asked about a specific document will either hallucinate or admit ignorance — it has never seen that document. RAG solves this by retrieving the passages most relevant to the question and passing them to the model as context. The model then answers from evidence rather than memory, and the answer can be traced back to a source passage.

## Pipeline

```
PDF
 │
 ▼
Text extraction
 │
 ▼
Chunking  ──────────►  overlapping text segments
 │
 ▼
Embedding model  ───►  vector per chunk
 │
 ▼
Chroma vector store  (persisted to disk)
 │
 │        ┌──────────────────────────┐
 │        │  User question           │
 │        └────────────┬─────────────┘
 │                     ▼
 │              embed question
 │                     │
 └──────► similarity search (top-k nearest chunks)
                       │
                       ▼
        retrieved context + question → LLM
                       │
                       ▼
                  grounded answer
```

**Indexing (once):** the PDF is parsed, split into overlapping chunks, embedded, and stored in a persistent Chroma collection.

**Querying (per question):** the question is embedded with the same model, Chroma returns the top-k most similar chunks by vector distance, and those chunks are injected into the prompt as context for the LLM.

## Stack

| Component | Choice |
|---|---|
| Vector store | Chroma (persistent, local) |
| Embeddings | [FILL IN — e.g. sentence-transformers all-MiniLM-L6-v2 / OpenAI text-embedding-3-small] |
| LLM | [FILL IN — e.g. OpenAI GPT-4o-mini / local model via Ollama] |
| Orchestration | [FILL IN — e.g. LangChain / direct API calls] |
| PDF parsing | [FILL IN — e.g. PyPDF / pdfplumber] |

## Design choices

**Chunk size and overlap.** [FILL IN your values, e.g. "1000 characters with 200 character overlap."] Chunks need to be small enough that retrieval is precise, but large enough to carry self-contained meaning. Overlap prevents an answer from being split across a chunk boundary and lost.

**Top-k retrieval.** [FILL IN your k, e.g. "k=4."] Too few chunks and the answer may not be in context; too many and the signal gets diluted while token cost rises.

**Persistent store.** Embeddings are computed once and persisted to disk, so querying doesn't re-embed the corpus on every run.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook RAG.ipynb
```

Set your API key before running:

```bash
export [FILL IN e.g. OPENAI_API_KEY]=your_key_here
```

The notebook builds the index on first run and reuses the persisted Chroma store afterwards.

## Limitations and next steps

This is a working single-document pipeline, not a production system. What it does not yet do:

- **No API layer.** The natural next step is wrapping retrieval and generation behind a FastAPI service (`POST /ask`) so it can be consumed by a client rather than a notebook.
- **Naive chunking.** Fixed-size chunks split mid-sentence and ignore document structure. Section-aware or semantic chunking would improve retrieval precision on a structured paper.
- **Single embedding model, no reranking.** A cross-encoder reranker over the top-k results would improve relevance ordering before the context reaches the LLM.
- **No evaluation.** Retrieval quality is currently judged by inspection. Measuring hit-rate against a labelled set of question/passage pairs would make improvements verifiable rather than anecdotal.
- **Single document.** Multi-document support needs metadata filtering and source attribution in the answer.

## Author

Neel Hans — [GitHub](https://github.com/Sandhivigrahika) · [LinkedIn](https://www.linkedin.com/in/neel-hans-21646392)