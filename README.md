# RAG — Retrieval-Augmented Generation for PDF Q&A

A retrieval-augmented generation pipeline that answers questions about a PDF document by grounding an LLM's response in relevant passages retrieved from the document itself, rather than relying on the model's parametric knowledge.

The demo document is the Neural Collaborative Filtering paper (`ncfpaper.pdf`), so the system can be asked technical questions about NCF and will answer from the paper's actual contents.

**Runs entirely locally on CPU. No API key required.**

## Why RAG

An LLM asked about a specific document will either hallucinate or admit ignorance — it has never seen that document. RAG solves this by retrieving the passages most relevant to the question and passing them to the model as context. The model then answers from evidence rather than memory, and the answer can be traced back to a source passage.

## Pipeline

```
PDF
 │
 ▼
Text extraction  (PyPDF)
 │
 ▼
Chunking  ──────────►  1000 chars, 200 overlap → 76 chunks
 │
 ▼
Embedding model  ───►  all-MiniLM-L6-v2 → 384-dim vector per chunk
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
 └──────► similarity search (top-3 nearest chunks)
                       │
                       ▼
        retrieved context + question → flan-t5-base
                       │
                       ▼
                  grounded answer + source pages
```

**Indexing (once):** the PDF is parsed, split into overlapping chunks, embedded, and stored in a persistent Chroma collection. 10 pages → 76 chunks.

**Querying (per question):** the question is embedded with the same model, Chroma returns the top-3 most similar chunks by vector distance, and those chunks are injected into the prompt as context for the LLM.

## Stack

| Component | Choice |
|---|---|
| Vector store | Chroma (persistent, local) |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (384-dim) |
| LLM | `google/flan-t5-base` via HuggingFace `transformers`, CPU |
| Orchestration | LangChain |
| PDF parsing | PyPDF (`PyPDFLoader`) |

## Design choices

**Chunk size and overlap.** 1000 characters with 200 characters of overlap. Chunks need to be small enough that retrieval is precise, but large enough to carry self-contained meaning. Overlap prevents an answer from being split across a chunk boundary and lost. `RecursiveCharacterTextSplitter` prefers paragraph and sentence boundaries, so it only cuts mid-sentence as a last resort.

**Top-k retrieval.** k=3. Too few chunks and the answer may not be in context; too many and the signal gets diluted while token cost rises. Three chunks is also roughly the most that fits inside flan-t5's input window (see below).

**Persistent store.** Embeddings are computed once and persisted to disk, so querying doesn't re-embed the corpus on every run. The notebook rebuilds the index only if `Chroma_storage/` is absent.

**Grounding prompt.** The prompt instructs the model to answer from the supplied context only, and to say it doesn't know otherwise. This turns an ungrounded answer into a visible failure rather than a plausible-sounding hallucination.

**No agent.** An earlier version wrapped the retriever as a tool for a ReAct agent. That was the wrong shape: retrieval here is unconditional — every question needs the document — so there is nothing for an agent to decide, and ReAct-style reasoning is well beyond what a 250M-parameter seq2seq model can produce. A direct retrieve → stuff → generate chain is simpler, faster, and deterministic.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook RAG.ipynb
```

Run the cells top to bottom. The first run downloads the two models (~350MB combined) and builds the index; subsequent runs reuse the persisted Chroma store and the local model cache.

No API key needed — both models are open-weight and run on CPU.

## Limitations and next steps

This is a working single-document pipeline, not a production system.

**The generator is the ceiling.** `flan-t5-base` is a 250M-parameter model with a 512-token input window. The prompt (3 chunks + question) exceeds that and is truncated, and the answers are short even when retrieval hands the model exactly the right passage. This is a deliberate trade for a free, local, dependency-light system. `google/flan-t5-large` is a one-line swap (`model_id`) and noticeably better; a hosted model would be better still. The retrieval half is unchanged either way.

What it does not yet do:

- **No API layer.** The natural next step is wrapping retrieval and generation behind a FastAPI service (`POST /ask`) so it can be consumed by a client rather than a notebook.
- **Naive chunking.** Fixed-size chunks split mid-sentence and ignore document structure. Section-aware or semantic chunking would improve retrieval precision on a structured paper.
- **Single embedding model, no reranking.** A cross-encoder reranker over the top-k results would improve relevance ordering before the context reaches the LLM.
- **No evaluation.** Retrieval quality is currently judged by inspection. Measuring hit-rate against a labelled set of question/passage pairs would make improvements verifiable rather than anecdotal.
- **Single document.** Multi-document support needs metadata filtering in the retriever; source attribution is already in place (answers cite the page each chunk came from).

## Author

Neel Hans — [GitHub](https://github.com/Sandhivigrahika) · [LinkedIn](https://www.linkedin.com/in/neel-hans-21646392)
