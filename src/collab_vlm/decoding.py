"""Decode sampled actions without hiding protocol violations."""
from __future__ import annotations


def generation_eos_ids(model, tokenizer):
    """Use the declared generation stop IDs, with config/tokenizer fallbacks."""
    for source in (getattr(model, "generation_config", None),
                   getattr(model, "config", None), tokenizer):
        value = getattr(source, "eos_token_id", None)
        if value is not None:
            return tuple(value) if isinstance(value, (list, tuple)) else (value,)
    return ()


def decode_action(tokenizer, tokens, *, eos_ids=()):
    """Remove only one terminal stop token; retain all other tokens and spaces.

    Work on a copy: the original action IDs, log probabilities and loss masks
    must still include EOS. Internal EOS and other special tokens are malformed
    action content, which downstream contract/answer validation must see.
    """
    ids = list(tokens)
    if ids and ids[-1] in eos_ids:
        ids.pop()
    return tokenizer.decode(ids, skip_special_tokens=False,
                            clean_up_tokenization_spaces=False)
