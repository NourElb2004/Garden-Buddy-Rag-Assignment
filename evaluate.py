"""Run or summarize the paired Garden Buddy evaluation using its GPT-6 judge review."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
TOP_K = 3
RESULTS_PATH = ROOT / "evaluation_results.json"
JUDGE_PATH = ROOT / "evaluation_llm_judge.json"
QUESTIONS = [
    {
        "question": "How many inches of water per week do tomato plants need?",
        "reference": "Tomatoes need 1 to 2 inches of water per week. Water deeply and infrequently.",
        "source": "Tomatoes_in_the_Garden.pdf",
        "page": 2,
    },
    {
        "question": "How deep in inches should carrot seeds be planted?",
        "reference": "Plant carrot seeds about one quarter to one half inch deep.",
        "source": "Carrots_in_the_Garden.pdf",
        "page": 1,
    },
    {
        "question": "What soil texture and drainage does basil prefer?",
        "reference": "Basil prefers fertile, well-drained loamy soil rich in organic matter.",
        "source": "Basil_in_the_Garden.pdf",
        "page": 1,
    },
    {
        "question": "When should crisphead lettuce be harvested?",
        "reference": "Harvest crisphead lettuce when the heads are firm.",
        "source": "Lettuce_in_the_Garden.pdf",
        "page": 2,
    },
    {
        "question": "How many inches of water per week do cucumber plants need?",
        "reference": "Cucumbers need 1 to 2 inches of water per week, depending on plant size.",
        "source": "Cucumber_in_the_Garden.pdf",
        "page": 2,
    },
    {
        "question": "How deep in inches should pea seeds be planted?",
        "reference": "Plant pea seeds one half to one inch deep.",
        "source": "Peas_in_the_Garden.pdf",
        "page": 1,
    },
    {
        "question": "How deep in inches should bean seeds be planted?",
        "reference": "Plant bean seeds one inch deep.",
        "source": "Beans_in_the_Garden.pdf",
        "page": 1,
    },
    {
        "question": "How many days after sowing do radish roots generally mature?",
        "reference": "Radish roots generally mature 25 to 45 days after seeding, depending on variety.",
        "source": "Radishes_In_The_Garden.pdf",
        "page": 2,
    },
    {
        "question": "What soil drainage conditions do pepper plants need?",
        "reference": "Peppers need well-drained soil.",
        "source": "Peppers_in_the_Garden.pdf",
        "page": 1,
    },
    {
        "question": "How many weeks before the last spring frost should spinach seeds be planted?",
        "reference": "Plant spinach seeds 2 to 3 weeks before the last spring frost.",
        "source": "Spinach_in_the_Garden.pdf",
        "page": 1,
    },
]


def load_judge_reviews():
    data = json.loads(JUDGE_PATH.read_text(encoding="utf-8"))
    return data, {row["question"]: row for row in data["ratings"]}


def matched_judgment(question, mode, answer, sources, reviews):
    """Reuse a judgment only for the exact reviewed answer and RAG context."""
    entry = reviews.get(question, {}).get(mode)
    if not entry or entry.get("answer") != answer:
        return None
    if mode == "with_rag":
        reviewed_sources = entry.get("retrieved_passages")
        current_sources = [
            {key: source[key] for key in ("file", "page", "text")}
            for source in sources
        ]
        if reviewed_sources != current_sources:
            return None
    return {
        key: entry[key]
        for key in (
            "relevance",
            "correctness",
            "completeness",
            "groundedness",
            "overall",
            "rating",
            "rationale",
        )
    }


def mean(values):
    return sum(values) / len(values) if values else None


def normalized_tokens(text):
    """Lowercase words and numbers, ignoring punctuation for lexical overlap."""
    return re.findall(r"[a-z]+|\d+", text.lower())


def lexical_scores(answer, reference):
    """Compute multiset token precision, recall, and F1 against the reference."""
    answer_tokens = Counter(normalized_tokens(answer))
    reference_tokens = Counter(normalized_tokens(reference))
    overlap = sum((answer_tokens & reference_tokens).values())
    precision = overlap / sum(answer_tokens.values()) if answer_tokens else 0.0
    recall = overlap / sum(reference_tokens.values()) if reference_tokens else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"token_precision": precision, "token_recall": recall, "token_f1": f1}


def summarize_automatic_scores(results):
    summary = {}
    for mode in ("with_rag", "without_rag"):
        summary[mode] = {
            metric: round(mean([row["automatic_scores"][mode][metric] for row in results]), 4)
            for metric in ("token_precision", "token_recall", "token_f1")
        }
    return summary


def summarize_judgments(results, judge_model):
    summary = {"judge_model": judge_model}
    for mode in ("with_rag", "without_rag"):
        reviewed = [
            row["llm_judge"][mode]
            for row in results
            if row["llm_judge"][mode] is not None
        ]
        summary[mode] = {}
        for metric in ("relevance", "correctness", "completeness", "overall"):
            average = mean([row[metric] for row in reviewed])
            summary[mode][metric] = round(average, 2) if average is not None else None
        summary[mode]["rating_counts"] = {
            rating: sum(row["rating"] == rating for row in reviewed)
            for rating in ("Correct", "Partial", "Incorrect")
        }
        summary[mode]["judged_answers"] = len(reviewed)
    rag_groundedness = [
        row["llm_judge"]["with_rag"]["groundedness"]
        for row in results
        if row["llm_judge"]["with_rag"] is not None
        and row["llm_judge"]["with_rag"]["groundedness"] is not None
    ]
    summary["with_rag"]["groundedness"] = round(mean(rag_groundedness), 2) if rag_groundedness else None
    summary["without_rag"]["groundedness"] = None
    return summary


def write_judge_matrix(results, output_path):
    fields = ["question"]
    for prefix in ("rag", "no_rag"):
        fields.extend(
            f"{prefix}_{field}"
            for field in (
                "relevance",
                "correctness",
                "completeness",
                "groundedness",
                "overall",
                "rating",
                "rationale",
            )
        )
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in results:
            matrix_row = {"question": row["question"]}
            for mode, prefix in (("with_rag", "rag"), ("without_rag", "no_rag")):
                judgment = row["llm_judge"][mode] or {}
                matrix_row.update({f"{prefix}_{key}": value for key, value in judgment.items()})
            writer.writerow(matrix_row)


def write_score_matrices(results, output_dir):
    score_fields = ["question"] + [
        f"{prefix}_{metric}"
        for prefix in ("rag", "no_rag")
        for metric in ("token_precision", "token_recall", "token_f1")
    ]
    with (output_dir / "evaluation_auto_score_matrix.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=score_fields)
        writer.writeheader()
        for row in results:
            output = {"question": row["question"]}
            for mode, prefix in (("with_rag", "rag"), ("without_rag", "no_rag")):
                output.update({f"{prefix}_{key}": round(value, 4) for key, value in row["automatic_scores"][mode].items()})
            writer.writerow(output)

    rating_fields = ["question", "rag_rating", "rag_overall", "rag_rationale", "no_rag_rating", "no_rag_overall", "no_rag_rationale"]
    with (output_dir / "evaluation_rating_matrix.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rating_fields)
        writer.writeheader()
        for row in results:
            output = {"question": row["question"]}
            for mode, prefix in (("with_rag", "rag"), ("without_rag", "no_rag")):
                judgment = row["llm_judge"][mode] or {}
                output[f"{prefix}_rating"] = judgment.get("rating", "")
                output[f"{prefix}_overall"] = judgment.get("overall", "")
                output[f"{prefix}_rationale"] = judgment.get("rationale", "")
            writer.writerow(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument("--top-k", type=int, help=f"Retrieved passages per RAG question (default: {TOP_K})")
    run_mode.add_argument(
        "--reuse",
        action="store_true",
        help="Summarize the saved answers and GPT-6 judgments without regenerating answers",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT,
        help="Folder for generated reports (default: the project folder)",
    )
    args = parser.parse_args()
    top_k = TOP_K if args.top_k is None else args.top_k
    if top_k < 1:
        parser.error("--top-k must be at least 1")

    judge_data, reviews = load_judge_reviews()
    if args.reuse:
        if not RESULTS_PATH.exists():
            parser.error("--reuse requires an existing evaluation_results.json")
        previous = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        top_k = previous["methodology"]["top_k"]
        min_context_similarity = previous["methodology"].get("min_context_similarity")
        previous_by_question = {row["question"]: row for row in previous["results"]}
        answer_rows = []
        for item in QUESTIONS:
            old = previous_by_question[item["question"]]
            answer_rows.append(
                {
                    "question": item["question"],
                    "reference_answer": item["reference"],
                    "reference_source": {"file": item["source"], "page": item["page"]},
                    "with_rag": old["with_rag"],
                    "without_rag": old["without_rag"],
                    "sources": old["sources"],
                }
            )
    else:
        from garden_rag import MIN_CONTEXT_SIMILARITY, answer_question, generate_answer

        min_context_similarity = MIN_CONTEXT_SIMILARITY
        answer_rows = []
        for number, item in enumerate(QUESTIONS, start=1):
            question = item["question"]
            print(f"Question {number}/{len(QUESTIONS)}: {question}", flush=True)
            rag_answer, passages = answer_question(question, top_k=top_k)
            answer_rows.append(
                {
                    "question": question,
                    "reference_answer": item["reference"],
                    "reference_source": {"file": item["source"], "page": item["page"]},
                    "with_rag": rag_answer,
                    "without_rag": generate_answer(question),
                    "sources": [
                        {
                            "file": chunk["source"],
                            "page": chunk["page"],
                            "score": round(score, 3),
                            "text": chunk["text"],
                        }
                        for chunk, score in passages
                    ],
                }
            )

    results = []
    for row in answer_rows:
        row["automatic_scores"] = {
            mode: lexical_scores(row[mode], row["reference_answer"])
            for mode in ("with_rag", "without_rag")
        }
        row["llm_judge"] = {
            "with_rag": matched_judgment(
                row["question"], "with_rag", row["with_rag"], row["sources"], reviews
            ),
            "without_rag": matched_judgment(
                row["question"], "without_rag", row["without_rag"], [], reviews
            ),
        }
        results.append(row)

    summary = summarize_judgments(results, judge_data["judge_model"])
    summary["automatic_scores"] = summarize_automatic_scores(results)
    payload = {
        "methodology": {
            "question_count": len(QUESTIONS),
            "top_k": top_k,
            "answer_model": "google/flan-t5-base",
            "judge_model": judge_data["judge_model"],
            "judge_method": judge_data["judge_type"],
            "rubric": judge_data["rubric"],
            "answer_matching": "Saved judgments are included only when the answer matches exactly; RAG judgments also require the reviewed passages to match.",
        },
        "summary": summary,
        "results": results,
    }
    if min_context_similarity is not None:
        payload["methodology"]["min_context_similarity"] = min_context_similarity
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / RESULTS_PATH.name
    judge_matrix = output_dir / "evaluation_llm_judge_matrix.csv"
    results_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_judge_matrix(results, judge_matrix)
    write_score_matrices(results, output_dir)
    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Results and matching GPT-6 judgments: {results_path}")
    print(f"GPT-6 judge matrix: {judge_matrix}")
    print(f"Automatic score matrix: {output_dir / 'evaluation_auto_score_matrix.csv'}")
    print(f"Rating matrix: {output_dir / 'evaluation_rating_matrix.csv'}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
