# CampusHelp AI 🎓

A small RAG app that answers student questions **only** from the NITK Academic & Hostel Rulebook
(`campus_handbook.pdf`), and cites the chunks it used. If the handbook doesn't have the answer, it says so.

You can switch between **No RAG**, **Keyword** (BM25), **Semantic** (ChromaDB + Hugging Face embeddings) and
**Hybrid** (Reciprocal Rank Fusion) to compare them live.

## Video Links
Code Explanation: https://drive.google.com/file/d/1-ttuU-3DHTQVEKiEYD4n8i2qRmN_jDwY/view?usp=drive_link
Demo: https://drive.google.com/file/d/11GpcFhdgu9CxNJ5DVJUbfhTpdTQlUtKj/view?usp=drive_link
## Files

| File | What it does |
| --- | --- |
| `retriever.py` | Stages 1 and 2: reads and cleans the PDF, makes 500-char chunks, builds ChromaDB + BM25 indexes, and has the three search functions |
| `backend.py` | Stage 3: FastAPI. `POST /ask` retrieves the top 3 chunks and asks Gemini with a strict "context only" prompt |
| `app.py` | Stage 4: Streamlit UI with a mode selector, the answer, a "View Retrieved Sources" panel, and an optional No RAG side-by-side |
| `lab_log.md` | Results, the Lab Log answers, reading takeaways, and how building it went |
| `screenshots/` | No RAG vs Hybrid, and retrieved sources |

**About the LLM:** the spec suggests the Hugging Face Inference API, but my free credits ran out (*402 Payment
Required*). The evaluators allowed Gemini instead, so answers come from `gemini-2.5-flash`. The embeddings are still
Hugging Face (`all-MiniLM-L6-v2`).

## Run it

```bash
pip install -r requirements.txt
```

Get a free key at https://aistudio.google.com/apikey and set it in the terminal (never in code):

```powershell
$env:GEMINI_API_KEY = "your_key"        # Git Bash: export GEMINI_API_KEY=your_key
```

```bash
python retriever.py              # Stages 1-2: chunk count + search comparison
uvicorn backend:app --reload     # Stage 3: then open http://localhost:8000/docs
streamlit run app.py             # Stage 4: in a second terminal
```

To test the API, send `{"query": "What is the hostel curfew time?", "search_mode": "hybrid"}` to `/ask` in /docs.
The `search_mode` can be `keyword`, `semantic`, `hybrid` or `none`.

## How it works

1. **Index:** `pypdf` reads the handbook, the repeated page footer is removed, and the text is split into 500-character
   chunks (`chunk_0` … `chunk_62`). The same chunks go into ChromaDB (384-number embeddings, cosine) and BM25.
2. **Retrieve:** keyword (BM25 on lowercased words, keeping codes like `F1.3` whole), semantic (nearest embeddings), or hybrid
   (each chunk scores `1/(60 + rank)` from each list, summed).
3. **Generate:** the top 3 chunks and their IDs go to Gemini with the instruction *"Answer using ONLY the provided context.
   Cite the Chunk ID(s) used. If the answer is not in the context, reply: 'I could not find this information in the campus
   handbook.'"* In `none` mode the question goes to Gemini with no context, as a baseline.

## Troubleshooting

- **Key not set or invalid:** set `GEMINI_API_KEY` in the uvicorn terminal and restart uvicorn.
- **Model not found (404):** `$env:GEMINI_MODEL = "gemini-2.5-flash"` (or another model your key lists).
- **429:** free-tier rate limit, so wait a minute.
- **Streamlit can't reach the backend:** start uvicorn first.
