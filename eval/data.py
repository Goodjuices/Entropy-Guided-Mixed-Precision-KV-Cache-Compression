"""LongBench v1 PassageRetrieval-en data and the canonical ELEC576 split."""
import json
import random
import re
from pathlib import Path


def load_examples(path):
    rows = []
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("_id", "input", "context"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Missing or empty {key} on line {lineno}")
            answers = row.get("answers")
            if not isinstance(answers, list) or not answers or not all(
                isinstance(a, str) and re.fullmatch(r"Paragraph ([1-9]|[12]\d|30)", a)
                for a in answers
            ):
                raise ValueError(f"Invalid reference answers on line {lineno}")
            if row["_id"] in seen:
                raise ValueError(f"Duplicate example ID on line {lineno}")
            seen.add(row["_id"])
            rows.append(row)
    return rows


def fixed_splits(examples):
    ids = sorted(row["_id"] for row in examples)
    if len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError("Expected exactly 200 unique PassageRetrieval-en examples")
    random.Random(576).shuffle(ids)
    return {"tune": ids[:20], "test": ids[20:]}


def load_split(path, examples, split):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest != fixed_splits(examples):
        raise ValueError("Split manifest differs from the canonical seed-576 split")
    by_id = {row["_id"]: row for row in examples}
    return [by_id[eid] for eid in manifest[split]]
