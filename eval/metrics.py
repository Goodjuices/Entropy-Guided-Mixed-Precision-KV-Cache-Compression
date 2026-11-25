"""LongBench PassageRetrieval-en scoring."""
import re


def retrieval_score(prediction, ground_truth, **kwargs):
    # Official semantics: https://github.com/THUDM/LongBench/blob/main/LongBench/metrics.py
    target = re.search(r"Paragraph (\d+)", ground_truth)
    if target is None:
        raise ValueError(f"Invalid reference answer: {ground_truth!r}")
    numbers = re.findall(r"\d+", prediction)
    return numbers.count(target.group(1)) / len(numbers) if numbers else 0.0
