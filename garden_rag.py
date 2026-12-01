"""Build and search a small index of gardening PDF passages."""

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path
from unicodedata import normalize

import numpy as np

PDF_FOLDER = Path(__file__).parent / "USU_Gardening_Expanded_Guides" / "PDFs"
INDEX_FOLDER = Path(__file__).parent / "index"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ANSWER_MODEL = "google/flan-t5-base"
CHUNK_SIZE = 150  # words
OVERLAP = 30  # words shared between consecutive chunks on the same page to preserve context
MIN_CONTEXT_SIMILARITY = 0.35
NO_CONTEXT_ANSWER = "I couldn't find enough relevant information in the gardening guides to answer that question."


@lru_cache(maxsize=1)
def embedding_model():
    """Load and cache the sentence embedding model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=1)
def answer_model():
    """Load and cache the answer model and its tokenizer."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    return (
        AutoTokenizer.from_pretrained(ANSWER_MODEL),
        AutoModelForSeq2SeqLM.from_pretrained(ANSWER_MODEL),
    )


def load_chunks(pdf_folder):
    """Extract readable text, keeping the PDF name and page for each chunk."""
    from pypdf import PdfReader

    chunks = []
    pdf_files = sorted(pdf_folder.glob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF files found in {pdf_folder}")

    for pdf_path in pdf_files:
        try:
            reader = PdfReader(pdf_path)
            for page_number, page in enumerate(reader.pages, start=1):
                words = re.sub(r"\s+", " ", page.extract_text() or "").split()
                for start in range(0, len(words), CHUNK_SIZE - OVERLAP):
                    chunk_words = words[start : start + CHUNK_SIZE]
                    if not chunk_words:
                        continue
                    chunks.append({
                        "source": pdf_path.name,
                        "page": page_number,
                        "text": " ".join(chunk_words),
                    })
                    # Stop once the final page chunk has been added.
                    if start + CHUNK_SIZE >= len(words):
                        break
        except Exception as error:
            raise RuntimeError(f"Could not read {pdf_path.name}: {error}") from error
        print(f"Read {pdf_path.name}")

    if not chunks:
        raise ValueError("No readable text found in the PDFs.")
    return chunks


def build_index():
    """Create embeddings once and save them alongside the source passages."""
    chunks = load_chunks(PDF_FOLDER)
    print(f"Embedding {len(chunks)} chunks. The model may download on first use...")
    model = embedding_model()
    embeddings = model.encode(
        [chunk["text"] for chunk in chunks],
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    INDEX_FOLDER.mkdir(exist_ok=True)
    np.save(INDEX_FOLDER / "embeddings.npy", embeddings)
    with (INDEX_FOLDER / "chunks.json").open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)
    print(f"Index saved to {INDEX_FOLDER}")


def search(question, top_k=3):
    """Return the most similar chunks using NumPy cosine similarity."""
    if not question.strip():
        raise ValueError("Please enter a non-empty question.")
    if top_k < 1:
        raise ValueError("Top-K must be at least 1.")
    try:
        embeddings = np.load(INDEX_FOLDER / "embeddings.npy", allow_pickle=False)
        with (INDEX_FOLDER / "chunks.json").open(encoding="utf-8") as file:
            chunks = json.load(file)
    except FileNotFoundError as error:
        raise FileNotFoundError("Index not found. Run: python garden_rag.py index") from error
    if embeddings.ndim != 2 or len(embeddings) != len(chunks) or not chunks:
        raise ValueError("The index is invalid. Rebuild it with: python garden_rag.py index")
    model = embedding_model()
    question_vector = model.encode(question, convert_to_numpy=True)
    # cosine(A, B) = (A dot B) / (length(A) * length(B))
    denominator = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(question_vector)
    scores = np.divide(
        embeddings @ question_vector,
        denominator,
        out=np.zeros(len(embeddings), dtype=float),
        where=denominator != 0,
    )
    best_indices = np.argsort(scores)[::-1][:top_k]
    return [(chunks[index], float(scores[index])) for index in best_indices]


def retrieve_context(question, top_k=3):
    """Return up to Top-K passages that meet the minimum similarity for RAG."""
    return [
        (chunk, score)
        for chunk, score in search(question, top_k)
        if score >= MIN_CONTEXT_SIMILARITY
    ]


def normalize_fractions(text):
    """Use ASCII fractions and keep the whole number in a mixed fraction separate."""
    text = re.sub(r"(?<=\d)(?=[¼½¾⅐-⅟↉])", " ", text)
    text = re.sub(r"[¼½¾⅐-⅟↉]", lambda match: normalize("NFKC", match[0]), text)
    return text.replace("⁄", "/")


def make_prompt(question, results, tokenizer):
    """Build the prompt and return the exact context passages included in it."""
    question = normalize_fractions(question)
    if results is None:
        return f"Answer the question.\nQuestion: {question}\nAnswer:", []
    if not results:
        raise ValueError("RAG mode requires at least one retrieved passage.")
    instruction = "Answer the question using the context. If the context does not say, say you don't know."
    prefix = f"{instruction}\nQuestion: {question}\nContext:\n"
    suffix = "\nAnswer:"
    # Share the model's 512-token input limit among the passages.
    available = 512 - len(tokenizer.encode(prefix + suffix, add_special_tokens=True))
    if available < len(results) * 4:
        raise ValueError("The question or number of passages is too large for the model.")
    tokens_per_chunk = (available - len(results) * 2) // len(results)
    passages = []
    for chunk, _ in results:
        text = normalize_fractions(chunk["text"])
        tokens = tokenizer.encode(text, add_special_tokens=False)[:tokens_per_chunk]
        passages.append(tokenizer.decode(tokens, skip_special_tokens=True))
    prompt = prefix + "\n\n".join(passages) + suffix
    if len(tokenizer.encode(prompt, add_special_tokens=True)) > 512:
        raise ValueError("The prompt exceeds the model's input limit. Try fewer passages.")
    return prompt, passages


def generate_answer(question, results=None):
    """Generate an answer with retrieved passages, or with the question alone."""
    tokenizer, model = answer_model()
    prompt, _ = make_prompt(question, results, tokenizer)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    output = model.generate(**inputs, max_new_tokens=128)
    return tokenizer.decode(output[0], skip_special_tokens=True)


def answer_question(question, top_k=3, *, use_rag=True):
    """Return the answer and passages to show for the selected mode."""
    results = retrieve_context(question, top_k) if use_rag else None
    if use_rag and not results:
        return NO_CONTEXT_ANSWER, []

    answer = generate_answer(question, results)
    if use_rag and answer.casefold().strip(" .!?") in (
        "i don't know",
        "not enough information",
        "insufficient information",
    ):
        return NO_CONTEXT_ANSWER, []
    return answer, results or []


def main():
    parser = argparse.ArgumentParser(description="Index and search the Garden Buddy guides.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Extract and index the PDFs")
    search_parser = commands.add_parser("search", help="Find passages for a question")
    search_parser.add_argument("question", help="Your gardening question")
    search_parser.add_argument("--top-k", type=int, default=3, help="Number of results (default: 3)")
    answer_parser = commands.add_parser("ask", help="Answer using retrieved passages")
    answer_parser.add_argument("question", help="Your gardening question")
    answer_parser.add_argument("--top-k", type=int, default=3, help="Number of passages (default: 3)")
    answer_parser.add_argument("--no-rag", action="store_true", help="Answer without retrieving passages")
    args = parser.parse_args()

    if args.command == "index":
        build_index()
    elif args.command == "search":
        for rank, (chunk, score) in enumerate(search(args.question, args.top_k), start=1):
            print(f"\n{rank}. {chunk['source']} | page {chunk['page']} | similarity: {score:.3f}")
            print(chunk["text"])
    else:
        print("\nProcessing question (models may download on first use)...")
        answer, results = answer_question(args.question, args.top_k, use_rag=not args.no_rag)
        print(f"\nAnswer: {answer}")
        if results:
            print("\nRetrieved sources:")
            for chunk, score in results:
                print(f"- {chunk['source']}, page {chunk['page']} (similarity: {score:.3f})")


if __name__ == "__main__":
    main()
