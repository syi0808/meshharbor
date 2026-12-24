"""CLIP token ids for a prompt and for the empty prompt used as negative condition."""

from .checkpoints import read_json

LENGTH = 77


def token_ids(directory, prompt):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    padding = read_json(directory / "tokenizer_config.json")["pad_token"]
    if isinstance(padding, dict):
        padding = padding["content"]
    padding_id = tokenizer.token_to_id(padding)
    if padding_id is None:
        raise ValueError("CLIP padding token is missing from the local tokenizer.")
    tokenizer.enable_truncation(max_length=LENGTH)
    tokenizer.enable_padding(length=LENGTH, pad_id=padding_id, pad_token=padding)
    return [encoding.ids for encoding in tokenizer.encode_batch([prompt, ""])]
