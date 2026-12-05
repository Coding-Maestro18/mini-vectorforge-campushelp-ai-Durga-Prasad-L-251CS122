# CampusHelp AI: Lab Log

**Setup:** 500-character chunks, 50 overlap (63 chunks). Embeddings: Hugging Face `all-MiniLM-L6-v2` in ChromaDB.
Keyword: BM25. Hybrid: RRF (k = 60). LLM: `gemini-2.5-flash`, which the evaluators approved after the Hugging Face
Inference API returned *402 Payment Required* (free credits used up).

## Search comparison (Stage 2)

| Q | Question | Keyword | Semantic | Hybrid | Winner | Why |
| --- | --- | --- | --- | --- | --- | --- |
| Q1 | What is Form F1.3 used for? | Good | Okay | Good | Keyword | "F1.3" is a rare exact token. Semantic ranked the F1.2 chunk first |
| Q2 | What happens if I miss my final exam because I was sick? | Bad | Good | Okay | Semantic | "sick / final exam" vs "medical grounds / end-semester": same meaning, no shared words |
| Q3 | If I get an FF grade, can I take a make-up exam and what grade would I get? | Okay | Good | Good | Semantic / Hybrid | All found the rule. Keyword also pulled in an unrelated Honors chunk |
| Q4 | What is the hostel curfew time? | Okay | Good | Good | Semantic / Hybrid | The handbook never says "curfew", only "Hostel Entry Time" |

*Good = answer in top 3, okay = related but incomplete, bad = wrong section.*

## 1. Where No RAG hallucinated, and how RAG fixed it

**Q2: "What happens if I miss my final exam because I was sick?"** Without RAG, Gemini confidently listed what
"most colleges" do, steps that would "likely" happen. It sounded official, but none of it was the NITK rule. With Hybrid
RAG it answered from Section 4.6: *"you can apply for the I (Incomplete) grade ... by providing supporting documents
and certificates (Source: chunk_29)."*

The gym question was the extreme case: No RAG joked up a fee ("three dragon scales"), and RAG refused. On Q1, Q3 and Q4,
No RAG mostly just asked "which institution?". It was useless rather than wrong, and RAG gave the correct, cited answer every time.

## 2. Keyword vs Semantic vs Hybrid

- **Keyword won on exact codes (Q1).** BM25 put both F1.3 chunks at #1 and #2. Semantic put Form **F1.2** first, since the
  embeddings barely tell F1.2 and F1.3 apart.
- **Semantic won on paraphrases (Q2, Q4).** No shared words means BM25 has nothing to match: it returned a late-registration
  chunk for Q2. Semantic found the right chunk at #1 both times.
- **Hybrid** had the right chunk in the top 3 every time, so it's the safest default. But on Q2 it dropped the right chunk to #3,
  because a wrong chunk appeared in *both* lists and collected double RRF points. Gemini still answered correctly from it.

## 3. Did it refuse the unanswerable question?

Yes. For **"What is the fee for the campus gym?"**, Hybrid replied *"I could not find this information in the campus
handbook."* Search still returned 3 chunks (it always does), but they were about grade appeals and other unrelated rules.
The strict prompt ("use ONLY the provided context ... otherwise reply 'I could not find...'") is what made the model refuse
instead of guess. The search alone can't tell when nothing is relevant.

## Reading takeaways (Gao et al., Section II)

- **Indexing:** the survey's first RAG step is cleaning, chunking and embedding documents. For me that meant removing a
  repeated PDF footer and choosing chunk size: 200 split rules apart, 2000 blurred several into one.
- **Retrieval:** Naive RAG can miss relevant chunks or fetch wrong ones, which is why Advanced RAG adds hybrid retrieval.
  My table shows both failures (keyword on paraphrases, semantic on near-identical codes), and hybrid covering for each.
- **Generation:** the answer must be grounded in the retrieved context, or the model falls back on what it "knows". My
  strict prompt is what made the gym question refuse correctly.

## My experience building it

I'd never written Python before this. I'd only done C++ (Assignment 1, where I hand-built a small vector store with
cosine distance and top-K search). This time ChromaDB did that part for me, and the real work was cleaning, chunking and prompting.

A few things that stuck with me:
- The PDF footer showed up at the **top** of each page's text, not the bottom. I learned to print and count things instead of eyeballing them.
- My first clean-up made the text 3× longer, because `for line in text` loops over *characters* in Python. The output length
  (84,682 = 28,228 + 2 × 28,227) gave the bug away.
- Getting an LLM to answer was harder than RAG itself: an unsupported model, then a 402 for credits, then a local model
  that filled my disk, then a tiny one that just echoed headings. When Gemini finally answered *"before 9:00 PM ...
  (Source: chunk_57)"*, it all clicked.
- Splitting retrieval and generation into separate parts (a habit from Assignment 1's swappable components) meant
  switching the LLM didn't touch any search code.
