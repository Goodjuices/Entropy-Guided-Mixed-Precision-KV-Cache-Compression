"""Official LongBench v1 passage_retrieval_en prompt and generation limit."""
# https://github.com/THUDM/LongBench/tree/main/LongBench/config
ANSWER_INSTRUCTION = (
    "Please enter the number of the paragraph that the abstract is from. "
    'The answer format must be like "Paragraph 1", "Paragraph 2", etc.'
)
PROMPT = (
    "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine "
    "which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n"
    "{input}\n\n" + ANSWER_INSTRUCTION + "\n\nThe answer is: "
)
MAX_NEW_TOKENS = 32


def _messages(example):
    message = PROMPT.format(context=example["context"], input=example["input"])
    return [{"role": "user", "content": message}]


def build_input_ids(tok, example):
    return tok.apply_chat_template(
        _messages(example),
        add_generation_prompt=True, truncation=False, return_tensors="pt",
    )


def instruction_span(tok, example, input_ids):
    """Return the [start, end) token positions of the official answer instruction."""
    if not getattr(tok, "is_fast", False):
        raise ValueError("Instruction scoring requires a fast tokenizer with character offsets")
    rendered = tok.apply_chat_template(_messages(example), add_generation_prompt=True, tokenize=False)
    encoded = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    if encoded["input_ids"] != input_ids[0].tolist():
        raise ValueError("Could not align the instruction with the evaluated prompt")
    start = rendered.rindex(ANSWER_INSTRUCTION)
    end = start + len(ANSWER_INSTRUCTION)
    offsets = encoded["offset_mapping"]
    selected = [i for i, (left, right) in enumerate(offsets) if left < end and right > start]
    if not selected:
        raise ValueError("Could not find the answer instruction tokens")
    first, stop = selected[0], selected[-1] + 1
    text = tok.decode(encoded["input_ids"][first:stop], clean_up_tokenization_spaces=False)
    if text.strip() != ANSWER_INSTRUCTION:
        raise ValueError("Tokenizer boundaries do not isolate the answer instruction")
    return first, stop
