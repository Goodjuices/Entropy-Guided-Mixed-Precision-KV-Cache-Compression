"""Official LongBench v1 passage_retrieval_en prompt and generation limit."""
# https://github.com/THUDM/LongBench/tree/main/LongBench/config
PROMPT = (
    "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine "
    "which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n"
    "{input}\n\nPlease enter the number of the paragraph that the abstract is from. "
    'The answer format must be like "Paragraph 1", "Paragraph 2", etc.\n\nThe answer is: '
)
MAX_NEW_TOKENS = 32


def build_input_ids(tok, example):
    message = PROMPT.format(context=example["context"], input=example["input"])
    return tok.apply_chat_template(
        [{"role": "user", "content": message}],
        add_generation_prompt=True, truncation=False, return_tensors="pt",
    )
