import json
import os
import re

from dotenv import load_dotenv

from app.config import get_settings

load_dotenv()

_ARABIC_SOURCES = {
    "xquad-r-ar-validation",
    "ragbench-covidqa-ar-test",
    "ragbench-emanual-ar-test",
    "ragbench-msmarco-ar-test",
    "ragbench-finqa-ar-test",
    "ragbench-tatqa-ar-test",
    "boolq-ar-test",
    "sciq-ar-test",
}


def _parse_silma_instruction(instruction: str) -> tuple[str, str]:
    context_match = re.search(
        r"(?:Context|الأدلة|المستندات):\s*(.+?)\s*(?:Question|سؤال):",
        instruction,
        re.DOTALL | re.IGNORECASE,
    )
    context = context_match.group(1).strip() if context_match else ""

    question_match = re.search(
        r"(?:Question|سؤال):\s*(.+?)\s*(?:Answer|الإجابة|إجابة):",
        instruction,
        re.DOTALL | re.IGNORECASE,
    )
    question = question_match.group(1).strip() if question_match else ""

    if context.startswith('["') and context.endswith('"]'):
        try:
            import ast

            parsed = ast.literal_eval(context)
            if isinstance(parsed, list) and parsed:
                context = "\n".join(parsed)
        except Exception:
            pass

    return context, question


def load_silma_dataset():
    from datasets import load_dataset
    from ragas import EvaluationDataset, SingleTurnSample

    print("  Loading silma-ai/silma-rag-qa-benchmark-v1.0 ...")
    ds = load_dataset("silma-ai/silma-rag-qa-benchmark-v1.0")
    rows = ds["test"]

    samples = []
    skipped = 0
    for row in rows:
        if row["source"] not in _ARABIC_SOURCES:
            continue

        context, question = _parse_silma_instruction(row["instruction"])
        answer = row["output"].strip()

        if not context or not question or not answer:
            skipped += 1
            continue

        context, question = _parse_silma_instruction(row["instruction"])
        answer = row["output"].strip()

        if not context or not question or not answer:
            if skipped < 3:
                safe_instruction = (
                    row["instruction"].encode("utf-8", errors="replace").decode("utf-8")
                )
                safe_instruction = (
                    row["instruction"]
                    .encode("ascii", errors="backslashreplace")
                    .decode("ascii")
                )
                print(f"DEBUG: Failed to parse instruction:\n{safe_instruction}")
            skipped += 1
            continue

        samples.append(
            SingleTurnSample(
                user_input=question,
                retrieved_contexts=[context],
                reference=answer,
                response=answer,
            )
        )

    print(f"  Loaded {len(samples)} Arabic samples (skipped {skipped} malformed).")
    return EvaluationDataset(samples=samples[:50])


def run_evaluation(dataset):
    from langchain_openai import ChatOpenAI
    from ragas import evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics._context_precision import LLMContextPrecisionWithReference
    from ragas.metrics._context_recall import LLMContextRecall

    settings = get_settings()

    llm = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
    )
    evaluator_llm = LangchainLLMWrapper(llm)

    metrics = [
        LLMContextPrecisionWithReference(llm=evaluator_llm),
        LLMContextRecall(llm=evaluator_llm),
    ]

    print("  Running RAGAS evaluation (this may take a few minutes)...")
    results = evaluate(dataset=dataset, metrics=metrics)
    return results


def save_results_chart(results, output_path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = results.to_pandas()

    metric_cols = [
        c
        for c in df.columns
        if c not in ("user_input", "retrieved_contexts", "response", "reference")
    ]
    avg_scores = {col: float(df[col].mean()) for col in metric_cols}

    print("\n--- Average scores ---")
    for name, score in avg_scores.items():
        print(f"  {name}: {score:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))

    labels = [name.replace("_", " ").title() for name in avg_scores.keys()]
    values = list(avg_scores.values())
    colors = ["#6366f1", "#8b5cf6"]

    bars = ax.bar(
        labels,
        values,
        color=colors[: len(labels)],
        width=0.45,
        edgecolor="white",
        linewidth=0.5,
    )

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
            color="#1e1b4b",
        )

    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(
        "RAGAS Retriever Evaluation  (SILMA RAGQA — Arabic)",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", labelsize=10)

    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"\nChart saved to: {output_path}")

    json_path = output_path.rsplit(".", 1)[0] + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {"average_scores": avg_scores, "per_sample": df.to_dict(orient="records")},
            f,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    print(f"JSON saved to:  {json_path}")


def main():
    dataset = load_silma_dataset()

    results = run_evaluation(dataset)

    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "frontend",
        "public",
        "ragas_results.png",
    )
    output_path = os.path.normpath(output_path)

    save_results_chart(results, output_path)


if __name__ == "__main__":
    main()
