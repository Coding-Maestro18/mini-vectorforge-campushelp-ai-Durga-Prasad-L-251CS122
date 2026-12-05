import os
from typing import List, Literal
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai import types
from pydantic import BaseModel
import retriever

#using gemini api as it is feasible than running locally and is also free
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
TOP_K = 3
#stopping model from hallucinating
NOT_FOUND = "I could not find this information in the campus handbook."
#instructions
INSTRUCTION = (
    "You are CampusHelp AI answer the student's question using only the given context."
    "cite the chunk{ids} used. If the answer is not in the given chunks, reply: "
    f"'{NOT_FOUND}'"
)

app = FastAPI(title="CampusHelp AI", description="RAG over the NITK Academic & Hostel Rulebook")

#setting hybrid as default search if none are selected
class AskRequest(BaseModel):
    query: str
    search_mode: Literal["keyword", "semantic", "hybrid", "none"] = "hybrid"


class Source(BaseModel):
    id: str
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    search_mode: str
    model: str
    sources: List[Source]

#giving what exactly to output as also a prompt to the model
def build_prompt(query, chunks):
    context = "\n\n".join(f"[Chunk ID: {c['id']}]\n{c['text']}" for c in chunks)
    return (
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer in one or two complete sentences and end with the Chunk ID(s) you used, "
        "like: (Source: chunk_12)."
    )

#llm call
def ask_gemini(prompt, system_instruction=None):
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY environment variable is not set.")
    client = genai.Client(api_key=GEMINI_API_KEY)
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,           # low = stick closely to the context
                max_output_tokens=2048,
            ),
        )
    except Exception as exc:  # bad key, model not found, rate limit, no internet...
        raise HTTPException(status_code=502, detail=f"Gemini call failed: {exc}")
    return (response.text or "").strip()


#endpoints
@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": len(retriever.chunks), "model": GEMINI_MODEL}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query must not be empty")
    if req.search_mode == "none":
        #vanilla netwrok with no retrieval, no grounding rule. Used to show hallucination.
        answer = ask_gemini(query)
        return AskResponse(answer=answer, search_mode="none", model=GEMINI_MODEL, sources=[])
    search = retriever.searches[req.search_mode]
    chunks = search(query, k=TOP_K)
    if not chunks:
        answer = NOT_FOUND
    else:
        answer = ask_gemini(build_prompt(query, chunks), system_instruction=INSTRUCTION)
    return AskResponse(answer=answer, search_mode=req.search_mode, model=GEMINI_MODEL, sources=chunks)
