"""Sanity check of all five methods on a synthetic retrieval task (no dataset needed).

Each prompt hides 30 "room codes" in long filler text and asks for one of them,
so a method that evicts the needed sentence gives a wrong code.

    python scripts/smoke_test.py --tokens 4000 --budget 128 --examples 5
    python scripts/smoke_test.py --model Qwen/Qwen2.5-1.5B-Instruct --tokens 10000 --budget 512
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kvcomp import PRESETS, generate, load_model, make_config  # noqa: E402

WORDS = ("river city museum ancient north winter garden market station library bridge harbor valley "
         "festival council railway castle island forest temple village mountain coast province").split()


def make_prompt(n_words, seed):
    rng = random.Random(seed)
    rooms = rng.sample(range(100, 1000), 30)
    codes = {r: rng.randint(10000, 99999) for r in rooms}
    per_par = max(20, n_words // 30)
    paragraphs = []
    for i, r in enumerate(rooms):
        filler = " ".join(rng.choice(WORDS) for _ in range(per_par))
        cut = rng.randint(0, per_par)
        words = filler.split()
        fact = f"The access code of room {r} is {codes[r]}."
        paragraphs.append(f"Paragraph {i + 1}: " + " ".join(words[:cut] + [fact] + words[cut:]))
    target = rng.choice(rooms)
    prompt = ("Below are 30 paragraphs. Each one contains the access code of one room.\n\n"
              + "\n\n".join(paragraphs)
              + f"\n\nWhat is the access code of room {target}? Answer with the number only.")
    return prompt, str(codes[target])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tokens", type=int, default=4000, help="approximate prompt length")
    ap.add_argument("--budget", type=int, default=128, help="budget per KV head (FP16-pair units)")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--methods", nargs="+", default=list(PRESETS))
    args = ap.parse_args()

    model, tok = load_model(args.model)
    print(f"model on {model.device}, dtype {model.dtype}")
    correct = {m: 0 for m in args.methods}
    for ex in range(args.examples):
        text, answer = make_prompt(int(args.tokens / 1.4), seed=ex)
        ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                      add_generation_prompt=True, return_tensors="pt")
        print(f"\nexample {ex}: {ids.shape[1]} tokens, answer {answer}")
        for m in args.methods:
            cfg = make_config(m, budget_per_head=args.budget, window=args.window)
            out, st = generate(model, tok, ids, cfg, max_new_tokens=12)
            ok = answer in out
            correct[m] += ok
            ratio = st.get("byte_ratio", 1.0)
            kept = st.get("kept_tokens_per_head", st["n_input_tokens"])
            print(f"  {m:9s} {'OK ' if ok else 'BAD'} bytes {ratio:6.1%}  kept/head {kept:7.0f}  "
                  f"ttft {st['ttft_s']:.2f}s  -> {out!r}")
    print("\naccuracy:", {m: f"{c}/{args.examples}" for m, c in correct.items()})


if __name__ == "__main__":
    main()