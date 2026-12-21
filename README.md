# PDF RAG Pipeline: LangChain + OpenAI + Chroma (Hybrid Search)
 
A terminal-based Retrieval-Augmented Generation (RAG) pipeline. It ingests a folder of PDFs, indexes them in Chroma, and answers natural-language questions with **the top 3 source citations** (document name, page, chunk position and a text snippet).
 
Tested on five research papers: *Attention Is All You Need*, *BERT*, *LoRA*, *LLaMA* and the original *RAG* paper.
 
```
PDFs -> PyPDFLoader -> RecursiveCharacterTextSplitter -> OpenAI embeddings -> Chroma
Question -> [Chroma vector search + BM25 keyword search] -> merged top 3 -> LLM -> answer + citations
```
 
## Features
 
* Ingests any number of PDFs from `data/` with no manual steps per file
* Per-page chunking, so every citation has an exact page number
* **Hybrid retrieval**: semantic vector search plus BM25 keyword search, merged with Reciprocal Rank Fusion
* Answers only from retrieved context, and says so when the answer isn't there
* Simple terminal interface with a built-in `test` command
## Project structure
 
```
RAG-Chatbot/
├── data/                # input PDFs
├── chroma_db/           # vector database (auto-created, git-ignored)
├── app.py               # FastAPI server: chat page + API
├── static/index.html    # chat page
├── render.yaml          # Render deployment config
├── main.py              # entry point: terminal prompt, prints answer + sources
├── config.py            # all settings in one place
├── ingest.py            # load PDFs -> split -> embed -> store in Chroma
├── retriever.py         # hybrid retriever (vector + BM25)
├── qa.py                # prompt + LLM chain
├── questions.txt        # test questions, one per line
├── requirements.txt
├── .env.example         # API key template
└── README.md
```
 
| File | Responsibility |
|---|---|
| `main.py` | Checks the API key, builds the database on first run, runs the question loop |
| `config.py` | Model names, chunk size/overlap, retrieval weights, `TOP_K` |
| `ingest.py` | `DirectoryLoader` + `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `OpenAIEmbeddings`, `Chroma` |
| `retriever.py` | `BM25Retriever` + Chroma retriever combined in an `EnsembleRetriever` |
| `qa.py` | Prompt template and `prompt | ChatOpenAI | StrOutputParser()` chain |
 
## Setup
 
```bash
git clone https://github.com/devalbhapkar21/RAG-Chatbot.git
cd RAG-Chatbot
python -m venv .venv
.venv\Scripts\activate          # Windows (use: source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```
 
Create a `.env` file in the project root (see `.env.example`):
 
```
OPENAI_API_KEY=sk-your-key-here
```
 
Copy your PDFs into the `data/` folder.
 
## Usage
 
```bash
python main.py
```
 
* On the first run, the PDFs are indexed automatically.
* Type a question at the `>` prompt.
* Other commands: `test` (runs everything in `questions.txt`), `ingest` (rebuild the database after changing PDFs), `exit`.
Example output:
 
```
ANSWER:
LoRA reduces trainable parameters by freezing the pre-trained weights and injecting trainable rank decomposition matrices [2].
 
TOP SOURCES:
  [1] lora.pdf | page 4 | chunk starts at char 2599
      "a subset of the pre-trained parameters. LoRA takes a step further..."
```
 
## Web app and API

```bash
uvicorn app:app --reload
```

Open http://localhost:8000 for the chat page, or http://localhost:8000/docs for the API docs.

* `POST /ask` with `{"question": "..."}` returns `{"answer": "...", "sources": [{"document", "page", "start_index", "snippet"}]}`
* `GET /health` is the health check

## Deploy on Render

1. In Render: **New > Blueprint**, select this repo (it reads `render.yaml`).
2. Enter `OPENAI_API_KEY` when asked, then deploy.

The build step runs `python ingest.py`, so the PDFs in `data/` are re-embedded on
every deploy. To change documents, commit the new PDFs and push.

The app has no login: anyone with the URL can spend your OpenAI credit, so set a
usage limit on the OpenAI key.

## Chunking strategy (and why)
 
| Setting | Value | Reason |
|---|---|---|
| Splitter | `RecursiveCharacterTextSplitter` | Tries paragraph, then line, then sentence, then word boundaries, so chunks rarely end mid-sentence |
| Chunk size | 800 characters (~150 words) | Large enough for a complete idea, small enough that each embedding stays focused on one topic |
| Overlap | 150 characters (~19%) | A fact that falls on a chunk boundary still appears whole in at least one chunk |
| Scope | Per page | Each chunk keeps its exact page number, so citations are trustworthy |
| Position | `add_start_index=True` | Stores where the chunk starts within its page; shown as the chunk reference |
 
**Trade-off:** chunking per page means a sentence that crosses a page break is split in two. I accepted this to keep citations exact.
 
## Hybrid search
 
| Retriever | Strength | Weakness |
|---|---|---|
| Vector (Chroma, `text-embedding-3-small`) | Matches meaning and paraphrases | Can blur rare exact terms such as acronyms and numbers |
| BM25 (`BM25Retriever`) | Matches exact words (e.g. "NSP", "512") | Misses synonyms and rephrased questions |
 
`EnsembleRetriever` runs both (each fetches `FETCH_K = 5` chunks), merges the rankings with Reciprocal Rank Fusion using equal weights (0.5 / 0.5), and the best `TOP_K = 3` chunks are sent to the LLM and cited. Set `USE_HYBRID = False` in `config.py` to compare against vector-only retrieval.
 
## Configuration
 
All values are in `config.py`:
 
| Setting | Meaning |
|---|---|
| `EMBED_MODEL`, `CHAT_MODEL` | OpenAI embedding and chat models |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | Chunking parameters |
| `USE_HYBRID` | `True` = vector + BM25, `False` = vector only |
| `FETCH_K` | Chunks fetched by each retriever before merging |
| `VECTOR_WEIGHT`, `BM25_WEIGHT` | Relative importance of each retriever |
| `TOP_K` | Chunks sent to the LLM and shown as citations |
 
After changing chunk settings, type `ingest` at the prompt to rebuild the database.
 
## Test results
 
Run with the `test` command on five questions, one per paper.
 
**Score: 4 / 5 answered correctly.**
 
| # | Question | Paper | Result | Notes |
|---|---|---|---|---|
| 1 | Layers in the Transformer encoder/decoder stacks and the model dimension | Attention Is All You Need | Correct | N = 6 layers, d_model = 512. All three sources from the right paper |
| 2 | What two pre-training tasks does BERT use? | BERT | **Failed** | Replied "couldn't find it". Retrieval missed the pre-training section (see analysis below) |
| 3 | How does LoRA reduce trainable parameters? | LoRA | Correct | Freezes pre-trained weights and injects trainable rank decomposition matrices |
| 4 | What data was LLaMA trained on, and how does LLaMA-13B compare to GPT-3? | LLaMA | Correct | Publicly available data only; LLaMA-13B outperforms GPT-3 despite being 10x smaller |
| 5 | The two main RAG components, and RAG-Sequence vs RAG-Token | RAG | Correct | Retriever + generator; Sequence uses one document for all tokens, Token can use a different one per token |
 
### Failure analysis (Q2)
 
* **What happened:** the top 3 sources were a BERT page about transfer learning, a BERT page about related work that mentions masked language models in passing, and an unrelated LoRA chunk. None contained the section that describes the two pre-training tasks, so the model correctly refused to guess rather than hallucinate.
* **Likely cause:** the question's key phrase, "pre-training tasks", is generic and also appears across the other papers, so both semantic and keyword scores favoured loosely related chunks. This is my reading of the output and was not isolated with an experiment.
* **Things to try:** include distinctive terms in the question (for example "masked language model and next sentence prediction"), raise `FETCH_K`, shift weight towards BM25, or add a reranker.
### Full test output
 
<details>
<summary>Q1: Transformer layers and model dimension (correct)</summary>
```
Q1: In the Transformer model, how many layers are in the encoder and decoder stacks of the base model, and what is the model dimension?
 
ANSWER:
The Transformer model has N = 6 identical layers in both the encoder and decoder stacks, and the model dimension is dmodel = 512 [1][2].
 
TOP SOURCES:
  [1] attention_is_all_you_need.pdf | page 3 | chunk starts at char 0
      "Figure 1: The Transformer - model architecture. The Transformer follows this overall architecture using stacked self-attention and point-wise, fully connected layers for both the encoder and decoder, ..."
  [2] attention_is_all_you_need.pdf | page 3 | chunk starts at char 679
      "LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layer..."
  [3] attention_is_all_you_need.pdf | page 6 | chunk starts at char 647
      "order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence. To this end, we add "positional encodings" to the input embeddings at the ..."
```
</details>
<details>
<summary>Q2: BERT pre-training tasks (failed)</summary>
```
Q2: What two pre-training tasks does BERT use?
 
ANSWER:
I couldn't find the specific pre-training tasks used by BERT in the provided documents.
 
TOP SOURCES:
  [1] bert.pdf | page 3 | chunk starts at char 1263
      "2017). Computer vision research has also demon- strated the importance of transfer learning from large pre-trained models, where an effective recipe is to ﬁne-tune models pre-trained with Ima- geNet (..."
  [2] bert.pdf | page 2 | chunk starts at char 614
      "uses masked language models to enable pre- trained deep bidirectional representations. This is also in contrast to Peters et al. (2018a), which uses a shallow concatenation of independently trained le..."
  [3] lora.pdf | page 10 | chunk starts at char 0
      "to maximize downstream performance? 2) Is the "optimal" adaptation matrix ∆W really rank- deﬁcient? If so, what is a good rank to use in practice? 3) What is the connection between ∆W and W ? Does ∆W ..."
```
</details>
<details>
<summary>Q3: LoRA parameter reduction (correct)</summary>
```
Q3: How does LoRA reduce the number of trainable parameters when fine-tuning a large language model?
 
ANSWER:
LoRA reduces the number of trainable parameters by freezing the pre-trained model weights and injecting trainable rank decomposition matrices into each layer of the Transformer architecture. This approach allows LoRA to significantly decrease the number of trainable parameters for downstream tasks, achieving a reduction by up to 10,000 times compared to traditional fine-tuning methods, while maintaining model quality and increasing training throughput [2].
 
TOP SOURCES:
  [1] lora.pdf | page 4 | chunk starts at char 2599
      "a subset of the pre-trained parameters. LoRA takes a step further and does not require the accumu- lated gradient update to weight matrices to have full-rank during adaptation. This means that when ap..."
  [2] lora.pdf | page 1 | chunk starts at char 703
      "expensive. We propose Low-Rank Adaptation, or LoRA, which freezes the pre- trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture, grea..."
  [3] lora.pdf | page 12 | chunk starts at char 2004
      "speciﬁc downstream tasks that were learned but not emphasized in the general pre-training model. 8 C ONCLUSION AND FUTURE WORK Fine-tuning enormous language models is prohibitively expensive in terms ..."
```
</details>
<details>
<summary>Q4: LLaMA training data and comparison with GPT-3 (correct)</summary>
 
```
Q4: What kind of data was LLaMA trained on, and how does LLaMA-13B compare with GPT-3?
 
ANSWER:
LLaMA was trained only on publicly available data, making it compatible with open-sourcing, while most existing models rely on data that is either not publicly available or undocumented [1]. LLaMA-13B outperforms GPT-3 on most benchmarks despite being 10× smaller [1][2].
 
TOP SOURCES:
  [1] llama.pdf | page 1 | chunk starts at char 2633
      "resulting models, called LLaMA, ranges from 7B to 65B parameters with competitive performance compared to the best existing LLMs. For instance, LLaMA-13B outperforms GPT-3 on most bench- marks, despit..."
  [2] llama.pdf | page 5 | chunk starts at char 664
      "most benchmarks despite being 10× smaller. 3.2 Closed-book Question Answering We compare LLaMA to existing large language models on two closed-book question answering benchmarks: Natural Questions (Kw..."
  [3] llama.pdf | page 6 | chunk starts at char 639
      "program that ﬁts the description and satisﬁes the test cases. In Table 8, we compare the pass@1 scores of our models with existing language mod- els that have not been ﬁnetuned on code, namely PaLM an..."
```
</details>
<details>
<summary>Q5: RAG components and RAG-Sequence vs RAG-Token (correct)</summary>
```
Q5: What are the two main components of the RAG model, and how do RAG-Sequence and RAG-Token differ?
 
ANSWER:
The two main components of the RAG model are: (i) a retriever p_eta(z|x) that returns distributions over text passages given a query x, and (ii) a generator p_theta(y_i|x,z,y_1:i-1) that generates the target sequence y based on the input sequence and the retrieved documents [2].
 
RAG-Sequence and RAG-Token differ in how they use the retrieved documents to generate text. The RAG-Sequence model uses the same retrieved document to predict each target token, while the RAG-Token model can predict each target token based on a different document [1].
 
TOP SOURCES:
  [1] rag.pdf | page 3 | chunk starts at char 0
      "by θ that generates a current token based on a context of the previous i-1 tokens y1:i-1, the original input x and a retrieved passage z. To train the retriever and generator end-to-end, we treat the retr..."
  [2] rag.pdf | page 2 | chunk starts at char 3868
      "2 Methods We explore RAG models, which use the input sequence x to retrieve text documents z and use them as additional context when generating the target sequence y. As shown in Figure 1, our models le..."
  [3] rag.pdf | page 6 | chunk starts at char 1906
      "with both models outperforming BART on Q-BLEU-1. 4 shows human evaluation results, over 452 pairs of generations from BART and RAG-Token. Evaluators indicated that BART was more factual than RAG in on..."
```
</details>
## Known limitations
 
* Scanned (image-only) PDFs contain no extractable text and would need OCR.
* Tables and equations are flattened to plain text, which can garble them.
* The BM25 index is rebuilt in memory at startup (fast for a few hundred chunks, slower for very large collections).
* Retrieval quality depends on how specific the question is; very generic phrasing (see Q2) can miss the right chunk.
## Possible improvements
 
* Add a cross-encoder reranker on the merged candidates
* Query rewriting or multi-query retrieval for vague questions
* Tune `FETCH_K`, chunk size and retriever weights against a larger evaluation set
* Add OCR for scanned PDFs
 
