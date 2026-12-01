# Team Members

Nour Mohamed Elbarawi	 -- 22100165
Mariam Mahmoud Mahrous	 -- 22100808
Youssef Mohamed Ibrahim	 -- 22100512
Omar Osama Mohamed	     -- 22101414


# Garden Buddy

Garden Buddy is a question-answering chatbot for home gardeners and beginners. It gives practical advice about vegetables and herbs, including planting depth, spacing, watering, soil, and harvesting.

## Purpose and knowledge base

The chatbot helps users find advice in a focused collection of growing guides. Its knowledge base contains 25 Utah State University Extension PDF guides, covering crops such as tomatoes, carrots, basil, lettuce, peas, and spinach. The original collection had 54 guides; 25 were retained to focus the project while meeting the assignment minimum of 20. The saved index contains 293 text chunks.

Planting dates and climate recommendations reflect Utah conditions and may need adjustment elsewhere. PDF extraction can omit or misread text, including fractions. Source details are in [`USU_Gardening_Expanded_Guides/Sources.csv`](USU_Gardening_Expanded_Guides/Sources.csv). The guides are published by [Utah State University Extension](https://extension.usu.edu/yardandgarden/fruits-vegetables-herbs/).

## How it works

1. **Extract and chunk:** `pypdf` extracts text. Pages are split into chunks of up to 150 words, with 30 words of overlap within each page. Each chunk records its PDF filename and page number.
2. **Embed:** `sentence-transformers/all-MiniLM-L6-v2` encodes passages and questions. Saved passages and vectors are in `index/`.
3. **Retrieve** — NumPy ranks passages by cosine similarity. RAG uses up to three passages by default, each with a score of at least 0.35. If none qualify, the chatbot declines the question and displays zero sources. Similarity measures topical relevance.
4. **Generate** — Hugging Face Transformers runs `google/flan-t5-base`. The prompt converts fraction symbols such as `½` to `1/2` to preserve them during tokenization. In RAG mode the model uses the retrieved passages and is prompted to acknowledge missing context. In no-RAG mode it receives only the question and uses its pretrained knowledge.

The app budgets 512 input tokens and up to 128 new output tokens for the answer model. In RAG mode the question, instructions, and all selected passages share those input tokens. The interface shows the full retrieved chunks, which may be longer than the excerpts passed to the model. The models are pretrained and are not fine-tuned for this project. The first run downloads model files and requires an internet connection; cached models can run locally.

## Chat interface

Start the Streamlit interface with `python -m streamlit run app.py`. The sidebar lets the user switch between:

- **Provided garden guides (RAG):** answers using relevant passages and shows guide names, pages, similarity scores, and passage text. If retrieval finds no qualifying passages or the model explicitly reports insufficient information, the app displays a decline message.
- **Model's pretrained knowledge (no RAG):** answers without searching or considering the garden documents; it shows no retrieved sources.

The interface also has a Top-K control, suggested questions, conversation history, and a **Start a new chat** button. Each response is labeled with its mode. History is kept in the Streamlit session for display. Each answer uses the current question, so follow-up questions should name the crop or topic again. Displayed sources identify retrieved passages; they are not independently verified citations for every answer claim.

## Evaluation method

The evaluation compares RAG and no-RAG answers to the same 10 questions using `google/flan-t5-base`. RAG uses up to three qualifying passages by default. No-RAG calls the answer model with the question alone. The prompts also differ between modes.

### GPT-6 LLM-as-a-judge

**GPT-6 (ChatGPT/Codex assistant)**. The judge considered each question, guide-based reference answer, and candidate answer; it also considered the retrieved passages when judging RAG groundedness. This is an in-session evaluation performed by the assistant model.The GPT-6 version label identifies the model used for this review; it is not a separately configured local model identifier.

The rubric scores each answer from 1 to 5 for relevance, correctness against the guide-based reference, and completeness. Overall is the mean of those three scores. RAG answers also receive a separate groundedness score from 1 to 5 based on retrieved passages; groundedness is not applicable to no-RAG. The judge assigns a summary label: Correct, Partial, or Incorrect. 

Two additional matrices are exported for each question:

- `evaluation_rating_matrix.csv` contains the Correct/Partial/Incorrect category, overall GPT-6 score, and rationale for both modes. Its ratings come from GPT-6; they are not independently supplied manual ratings.
- `evaluation_auto_score_matrix.csv` contains token precision, token recall, and token F1 for both modes. These are automatic lexical-overlap scores against the guide-based reference answer, not semantic judgments. They can undervalue short answers that are correct but use different wording.

For token scores, text is lowercased and split into alphabetic/numeric tokens; punctuation is ignored. Matching token counts are computed as a multiset overlap. Precision is overlap divided by candidate-answer tokens, recall is overlap divided by reference-answer tokens, and F1 is their harmonic mean. Scores are 0 when there is no overlap.

### Baseline results

These scores are from the archived run before fraction normalization and the relevance cutoff were added.

| GPT-6 judge score | With RAG | Without RAG |
|---|---:|---:|
| Relevance (1–5) | 4.90 | 3.70 |
| Correctness (1–5) | 3.60 | 1.40 |
| Completeness (1–5) | 3.20 | 1.30 |
| Overall (1–5) | 3.90 | 2.13 |
| Groundedness (1–5) | 3.90 | N/A |
| Correct | 5/10 (50%) | 1/10 (10%) |
| Partial | 3/10 (30%) | 0/10 (0%) |
| Incorrect | 2/10 (20%) | 9/10 (90%) |

The automatic token scores are means across the 10 answers in each mode:

| Automatic lexical score | With RAG | Without RAG |
|---|---:|---:|
| Token precision | 0.6375 | 0.0700 |
| Token recall | 0.1859 | 0.0283 |
| Token F1 | 0.2694 | 0.0343 |

RAG was judged Correct or Partial on 8 of 10 answers, while no-RAG was judged Correct or Partial on 1 of 10. The results indicate that RAG performed better on this particular question set; they do not establish general chatbot accuracy.

This is one greedy-generation run on 10 crop-specific questions. Scores may change if the model, prompt, index, or settings change. Per-question answers, scores, and rationales are kept in the evaluation result files listed below rather than reproduced in this README.

`evaluation_results.json` stores questions, both answers, reference answers, retrieved passages, computed token scores, and any matching judge scores. `evaluation_llm_judge.json` stores the GPT-6 judgments, rationales, and reviewed RAG passages. 
`evaluation_summary.json` contains aggregate judge and token-overlap scores; the three CSV matrices contain per-question results. Saved RAG judgments are reused only when both the answer and retrieved passages match exactly; no-RAG judgments require an exact answer match. Changed answers or retrieval context remain unjudged until a fresh GPT-6 review is recorded.

## Setup

Use Python 3.11. From the project folder:

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv-win
.\.venv-win\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-win\Scripts\Activate.ps1
```

If the project already has a Windows environment in `.venv-win`, use its Python directly. For example, run `.\.venv-win\Scripts\python.exe -m streamlit run app.py`. This also works if PowerShell blocks `Activate.ps1`. A virtual environment copied from macOS needs to be recreated for Windows.

**macOS / Linux**

```bash
python3.11 -m venv .venv-local
source .venv-local/bin/activate
python -m pip install -r requirements.txt
```

## Commands

Run commands from the project folder after installing dependencies.

Build the index before the first chat, search, or evaluation run. Rebuild it after adding, removing, or changing guide PDFs. This recreates the `index/` files used by the chatbot. The repository includes the index used for the baseline comparison.

### Build or rebuild the index

```bash
python garden_rag.py index
```

Run this once before starting the app or evaluation if no saved index is present.

The published comparison used the supplied `index/`. Rebuilding can change the extracted passage text and which saved RAG judgments match.

### Search or ask from the command line

```bash
python garden_rag.py search "How often should I water tomatoes?"
python garden_rag.py search "How do I grow basil?" --top-k 5
python garden_rag.py ask "How often should I water tomatoes?"
python garden_rag.py ask "How do I grow basil?" --top-k 3
python garden_rag.py ask "How often should I water tomatoes?" --no-rag
```

### Run the chatbot interface

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501`. If both model files have already been downloaded, you can set `$env:HF_HUB_OFFLINE = "1"` in PowerShell before starting the app or running the evaluation.

### Run the evaluation

To regenerate both modes' answers and write new reports under `evaluation_runs/`:

```bash
python evaluate.py --output-dir evaluation_runs/fresh
python evaluate.py --top-k 5 --output-dir evaluation_runs/top5
```

To reuse saved answers and attach the saved GPT-6 judgments without generating answers again:

```bash
python evaluate.py --reuse --output-dir evaluation_runs/reused
```

`--reuse` reads the saved answers and Top-K from the project folder's `evaluation_results.json` and recomputes the reports. Judgments are attached only when the answer text matches the reviewed answer exactly. RAG judgments also require the same retrieved passages. New or changed answers remain unjudged until reviewed and added to the GPT-6 judgment data. Omitting `--output-dir` writes the reports to the project folder.

## Project files

- `garden_rag.py` — index creation, retrieval, and answer generation.
- `app.py` — Streamlit chatbot interface.
- `evaluate.py` — paired RAG/no-RAG run and reuse of saved GPT-6 judgments.
- `USU_Gardening_Expanded_Guides/PDFs/` — source gardening guides.
- `index/` — saved chunks and embeddings.
- `evaluation_results.json` — questions, answers, references, retrieved passages, and matched judge scores.
- `evaluation_llm_judge.json` — GPT-6 scores and rationales for the saved answers.
- `evaluation_summary.json` — aggregate GPT-6 judge scores.
- `evaluation_llm_judge_matrix.csv` — per-question GPT-6 judge scores and rationales.
- `evaluation_rating_matrix.csv` — per-question GPT-6 Correct/Partial/Incorrect ratings (not human-entered manual ratings).
- `evaluation_auto_score_matrix.csv` — per-question token precision, recall, and F1 for RAG and no-RAG.
