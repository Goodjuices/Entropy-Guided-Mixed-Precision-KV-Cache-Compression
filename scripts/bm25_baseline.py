# bm25_baseline.py  —  keyword baseline for LongBench PassageRetrieval-en
# pip install rank_bm25 huggingface_hub
import json, re, zipfile
from huggingface_hub import hf_hub_download
from rank_bm25 import BM25Okapi

path = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
with zipfile.ZipFile(path) as z:
    name = next(n for n in z.namelist() if n.endswith("passage_retrieval_en.jsonl"))
    rows = [json.loads(line) for line in z.read(name).decode("utf-8").splitlines() if line.strip()]

tok = lambda s: re.findall(r"\w+", s.lower())
hits = {}
for ex in rows:
    paras = re.split(r"Paragraph \d+:", ex["context"])[1:]          # 30 paragraphs in order
    gold = int(re.search(r"\d+", ex["answers"][0]).group())
    scores = BM25Okapi([tok(p) for p in paras]).get_scores(tok(ex["input"]))
    hits[ex["_id"]] = int(scores.argmax()) + 1 == gold

print(f"paragraphs per example: {len(paras)} (should be 30)")
print(f"BM25 accuracy on all {len(hits)} examples: {sum(hits.values())}/{len(hits)}")