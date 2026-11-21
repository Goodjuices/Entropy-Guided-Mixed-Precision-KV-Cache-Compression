"""Print how entropy and per-head budgets are spread for a_only at different alpha values."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kvcomp import generate, load_model, make_config  # noqa: E402
from smoke_test import make_prompt  # noqa: E402

model, tok = load_model("Qwen/Qwen2.5-1.5B-Instruct")
text, answer = make_prompt(int(4000 / 1.4), seed=0)
ids = tok.apply_chat_template([{"role": "user", "content": text}],
                              add_generation_prompt=True, return_tensors="pt")

for alpha in [0.0, 0.25, 0.5, 1.0]:
    out, st = generate(model, tok, ids, make_config("a_only", budget_per_head=512, alpha=alpha))
    e = np.array(st["entropy"])            # [28 layers, 2 heads]
    b = np.array(st["head_budget_units"])  # candidate units per head
    print(f"alpha {alpha:4}: entropy min {e.min():.2f} max {e.max():.2f} | "
          f"budget min {b.min():6.0f} median {np.median(b):6.0f} max {b.max():6.0f} | answer {out!r}")

print("\nentropy per layer (head 0, head 1):")
for l, row in enumerate(np.array(st["entropy"])):
    print(f"  layer {l:2d}: {row[0]:.2f}  {row[1]:.2f}")