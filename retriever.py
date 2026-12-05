import os
import re
import chromadb
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

here = os.path.dirname(os.path.abspath(__file__))
handbook = os.environ.get("handbook", os.path.join(here, "campus_handbook.pdf"))
embed_mdl = "sentence-transformers/all-MiniLM-L6-v2"
refrnc_name = "campus_handbook"
repeating_txt = "NITK Surathkal - Academic & Hostel Rulebook"
rrf_k = 60

# Very common words that carry no meaning for keyword search.
stop_wrds = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am", "i", "my", "me",
    "of", "to", "in", "on", "at", "for", "by", "with", "and", "or", "if", "it", "its",
    "this", "that", "what", "which", "who", "whom", "how", "when", "where", "why",
    "do", "does", "did", "can", "could", "should", "would", "will", "shall", "may",
    "there", "their", "they", "them", "as", "from", "into", "about", "any", "all",
    "so", "not", "no", "but", "has", "have", "had", "you", "your", "we", "our",
}

#converting entire pdf to one string
def load_handbook(path=handbook):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
# .extract_text() returns an empty string when it reads nthng.
# then it falls back to adding empty string for safety
        text += (page.extract_text() or "") + "\n"
    return text

#removing unnecessary footers repeating in every page
#the re.fullmatch expects a regex so we use that advantage and also remove all strings like "Page 2" and
# so on with leading and preceding whitespaces
def clean_text(text):
    kept = []
    for line in text.split("\n"):
        if line.startswith(repeating_txt):
            continue
        if re.fullmatch(r"\s*Page \d+\s*", line):
            continue
        kept.append(line.strip())
    return "\n".join(kept)

#splitting text into chunks of 500 with overlap of 50
def make_chunks(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_text(text)

#tokenizing the text into individual strings keeping in mind that things like b.tech are valid tokens
#again we exploit regex to do so
def tokenize(text):
    tokens = re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", text.lower())
#removing stop words
    return [t for t in tokens if t not in stop_wrds]

#assiggning chunk ids to chunks and naming them like chunks_i form for better analysis for Chroma DB
chunks = make_chunks(clean_text(load_handbook()))
ids = [f"chunk_{i}" for i in range(len(chunks))]
id_to_txt = dict(zip(ids, chunks))

#creating embeddings
embed_model = SentenceTransformer(embed_mdl)

#using ephemeral client cause it stores the data in memory than storing it on disk
chroma_client = chromadb.EphemeralClient()
try:
    #deleting and creating a new chroma db collection every time you run so there is no logic interference
    chroma_client.delete_collection(refrnc_name)
except Exception:
    pass
collection = chroma_client.create_collection(
    name=refrnc_name,
    #using cosine distance for comparision
    metadata={"hnsw:space": "cosine"},
)
chunk_embeddings = embed_model.encode(chunks, normalize_embeddings=True).tolist()
collection.add(ids=ids, documents=chunks, embeddings=chunk_embeddings)

#kbm-25 for key word type searching
bm25 = BM25Okapi([tokenize(c) for c in chunks])

def keyword_search(query, k=3):
    scores = bm25.get_scores(tokenize(query))
    #sorting the indices based on search scores using lambda exprsn
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    results = []
    for i in ranked[:k]:
        # no query word appears in this chunk at all, so breaking to make it more efficient
        if scores[i] <= 0:
            break
        results.append({"id": ids[i], "text": chunks[i], "score": round(float(scores[i]), 4)})
    return results

#first embed query and use the embedded data to find closest chunk
def semantic_search(query, k=3):
    query_vec = embed_model.encode([query], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=query_vec, n_results=k)
    results = []
    for cid, doc, dist in zip(res["ids"][0], res["documents"][0], res["distances"][0]):
#instead of cosine distance we use cosine similarity cause we want similar values to have higher values
        results.append({"id": cid, "text": doc, "score": round(1 - float(dist), 4)})
    return results

#we use reciprocal rank function rrf for hybrid_search combining both keyword and semantic searches
def hybrid_search(query, k=3):
    keyword_ranked = keyword_search(query, k=10)
    semantic_ranked = semantic_search(query, k=10)
    fused = {}
    #working as a tuple
    for ranked_list in (keyword_ranked, semantic_ranked):
        #using enumerate so that we also get ranks at the same time
        for rank, item in enumerate(ranked_list, start=1):
            fused[item["id"]] = fused.get(item["id"], 0.0) + 1.0 / (rrf_k + rank)
    best = sorted(fused.items(), key=lambda pair: pair[1], reverse=True)[:k]
    return [{"id": cid, "text": id_to_txt[cid], "score": round(score, 4)} for cid, score in best]


searches = {"keyword": keyword_search,"semantic": semantic_search,"hybrid": hybrid_search,}

comp_qs = {
    "Q1 (exact match)": "What is Form F1.3 used for?",
    "Q2 (paraphrased)": "What happens if I miss my final exam because I was sick?",
    "Q3 (mixed)": "If I get an FF grade, can I take a make-up exam and what grade would I get?",
    "Q4 (standard factual)": "What is the hostel curfew time?",
}

if __name__ == "__main__":
    print(f"total : {len(chunks)}")
    print(f"Avg chunk length: {sum(len(c) for c in chunks) / len(chunks)} char")
    for cid in ids[:3]:
        print(f"\n{cid}\n{id_to_txt[cid]}")
    print("\n")
    for lb, qs in comp_qs.items():
        print(f"\n{lb}: {qs}")
        for mode, search in searches.items():
            hits = search(qs, k=3)
            print(f"  {mode:<8} -> " + ", ".join(f"{h['id']} ({h['score']})" for h in hits))
            for h in hits:
                preview = h["text"].replace("\n", " ")[:110]
                print(f"             {h['id']}: {preview}...")
