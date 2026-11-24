"""One grammar for vLLM/HF generation and differentiable policy replay.

The grammar depends only on public actions and geometric feasibility. It never
uses the answer key, necessity label, reward, or previous failed samples.
"""

from __future__ import annotations

from collections import OrderedDict as _OrderedDict
from functools import lru_cache
import json
import threading as _threading

VERSION = "tiles_v5_xgrammar_v7_plain_runs_shared_tagged_answer"
_V6 = "tiles_v5_xgrammar_v6_normalized_request_shared_tagged_answer"
# Historical trajectories must retain their sampled support when replayed.
REPLAY_VERSIONS = frozenset(
    {
        VERSION,
        _V6,
        "tiles_v5_xgrammar_v5_prefix_tree_shared_tagged_answer",
        "tiles_v5_xgrammar_v4_shared_tagged_answer",
    }
)


def _literal(value):
    return json.dumps(value, ensure_ascii=True)


def _tile_prefix_rules(sequences):
    """Encode the same finite action set without a large whole-string union.

    xgrammar 0.1.25 accepted 883 extra arrays for the previous 432-literal
    union. A distinct rule for every selected-ID prefix preserves the state
    needed to enforce connectivity and donor feasibility. It does not add,
    sort or repair any sampled tile selection.
    """
    trie = {}
    for sequence in sequences:
        node = trie
        for candidate_id in sequence:
            node = node.setdefault(candidate_id, {})
        node[None] = None
    rules = []
    counter = 0

    def emit(node, *, first=False):
        nonlocal counter
        name = f"tile_prefix_{counter}"
        counter += 1
        branches = [_literal("]")] if None in node else []
        for candidate_id, child in node.items():
            if candidate_id is None:
                continue
            child_name = emit(child)
            terminal = ("" if first else ",") + json.dumps(candidate_id)
            branches.append(f"{_literal(terminal)} {child_name}")
        rules.append(f"{name} ::= " + " | ".join(branches))
        return name

    first = emit(trie, first=True)
    return [f'tiles ::= "[" {first}', *rules]


def _encoded_characters(words, alphabets, char_class, *, exclude=False):
    """EBNF union (or complement) of fixed-width spellings in these alphabets."""
    if not alphabets:
        return "" if bool(words) != exclude else None
    if not words:
        return " ".join(map(char_class, alphabets)) if exclude else None
    branches = {}
    for initial in alphabets[0]:
        tail = _encoded_characters(
            {word[1:] for word in words if word[0] == initial},
            alphabets[1:],
            char_class,
            exclude=exclude,
        )
        if tail is not None:
            branches.setdefault(tail, []).append(initial)
    alternatives = [
        (char_class(initials) + " " + tail).strip() for tail, initials in branches.items()
    ]
    if not alternatives:
        return None
    return alternatives[0] if len(alternatives) == 1 else "(" + " | ".join(alternatives) + ")"


def _hex_spelling(codes, *, complement=False):
    def char_class(digits):
        chars = "".join(digits)
        return "[" + chars + "".join(ch.upper() for ch in chars if ch.isalpha()) + "]"

    return _encoded_characters(
        {f"{code:04x}" for code in codes}, ["0123456789abcdef"] * 4, char_class, exclude=complement
    )


def _raw_json_except(codes):
    """Match one valid UTF-8 JSON character outside the specified set.

    xgrammar 0.1.25 matches byte classes; a negated class with Unicode
    codepoints can be truncated to ASCII or fail compilation. Spell UTF-8
    explicitly and exclude only the listed codepoints, even across tokens.
    """

    def byte_class(values):
        # Singletons must stay byte classes: xgrammar inlines a singleton as
        # a Unicode literal, which would re-encode a high byte as two bytes.
        chars = "".join(f"\\x{byte:02x}" for byte in values)
        return "[" + (chars * 2 if len(values) == 1 else chars) + "]"

    continuation = range(0x80, 0xC0)
    widths = [
        [sorted(set(range(0x20, 0x80)) - {ord('"'), ord("\\")})],
        [range(0xC2, 0xE0), continuation],
        [[0xE0], range(0xA0, 0xC0), continuation],
        [range(0xE1, 0xED), continuation, continuation],
        [[0xED], range(0x80, 0xA0), continuation],
        [range(0xEE, 0xF0), continuation, continuation],
        [[0xF0], range(0x90, 0xC0), continuation, continuation],
        [range(0xF1, 0xF4), continuation, continuation, continuation],
        [[0xF4], range(0x80, 0x90), continuation, continuation],
    ]
    forbidden = [chr(code).encode() for code in codes]
    return " | ".join(
        _encoded_characters(
            {word for word in forbidden if len(word) == len(alphabets) and word[0] in alphabets[0]},
            alphabets,
            byte_class,
            exclude=True,
        )
        for alphabets in widths
    )


def _collaboration_request_rules():
    """Accept exactly nonblank JSON strings, excluding NONE after whitespace removal/casefold."""
    spaces = {code for code in range(0x10000) if chr(code).isspace()}
    special = spaces | set(map(ord, "nNoOeE"))
    raw_spaces = " | ".join(_literal(chr(code)) for code in sorted(spaces) if code >= 32)
    rules = [
        f'request_ws ::= {raw_spaces} | "\\\\" [tnfr] | "\\\\u" {_hex_spelling(spaces)}',
        f'request_other ::= {_raw_json_except(special)} | "\\\\" ["\\\\/b] | "\\\\u" {_hex_spelling(special, complement=True)}',
    ]
    for letter in "noe":
        cases = letter + letter.upper()
        rules.append(f'request_{letter} ::= [{cases}] | "\\\\u" {_hex_spelling(map(ord, cases))}')

    # Once a prefix differs from NONE, accept the ordinary unrestricted JSON
    # suffix. After NONE, only a nonspace character makes the request meaningful.
    return rules + [
        r'collaboration_request ::= "\"" request_ws* (request_n request_after_n | (request_o | request_e | request_other) request_tail)',
        r'request_after_n ::= request_ws* ("\"" | request_o request_after_no | (request_n | request_e | request_other) request_tail)',
        r'request_after_no ::= request_ws* ("\"" | request_n request_after_non | (request_o | request_e | request_other) request_tail)',
        r'request_after_non ::= request_ws* ("\"" | request_e request_after_none | (request_n | request_o | request_other) request_tail)',
        r"request_after_none ::= request_ws* (request_n | request_o | request_e | request_other) request_tail",
        r'request_tail ::= json_run "\""',
    ]


@lru_cache(maxsize=32)
def planner_constraint(collaborators):
    from collab_vlm.research_plan.multi_local import allowed_local_id_sequences

    if not collaborators or any(not isinstance(x, str) or x == "NONE" for x in collaborators):
        raise ValueError("planner constraints require public collaborator IDs")
    sequences = allowed_local_id_sequences()
    lead = '{"local_observation":'
    local_field = ',"local_evidence":'
    missing_field = ',"missing_information":'
    fields = (
        f"root ::= {_literal(lead)} text {_literal(local_field)} tiles "
        f"{_literal(missing_field)} text {_literal(',')} decision {_literal('}')}"
    )
    # The total generation token limit bounds prose, as in the prior planner.
    # No additional per-field character cap truncates the policy's description.
    grammar = "\n".join(
        [
            fields,
            # Standard JSON string characters and escapes, as in xgrammar's
            # builtin JSON grammar; '+' preserves the existing nonempty field rule.
            # v7: the same JSON-string language written as plain-character runs.
            # xgrammar fills masks ~65x faster; masks are identical to v6 (verified
            # on recorded contracts). json_character is kept for the request rules.
            r'text ::= "\"" ([^\0-\x1f\"\\\r\n] json_run | "\\" json_escape json_run) "\""',
            r'json_run ::= [^\0-\x1f\"\\\r\n]* ("\\" json_escape [^\0-\x1f\"\\\r\n]*)*',
            r'json_character ::= [^\0-\x1f\"\\\r\n] | "\\" json_escape',
            r'json_escape ::= ["\\/bfnrt] | "u" [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9] [A-Fa-f0-9]',
            *_tile_prefix_rules(sequences),
            *_collaboration_request_rules(),
            "decision ::= "
            + _literal('"collaborator":"NONE","request":"NONE","budget":"0"')
            + " | "
            + _literal('"collaborator":')
            + " collaborator "
            + _literal(',"request":')
            + " collaboration_request "
            + _literal(',"budget":')
            + " budget",
            "collaborator ::= " + " | ".join(_literal(json.dumps(x)) for x in collaborators),
            "budget ::= "
            + " | ".join(_literal(json.dumps(x)) for x in ("1/8", "1/4", "3/8", "1/2")),
        ]
    )
    return {
        "version": VERSION,
        "stage": "contract",
        "grammar": grammar,
        "local_valid_sets": len(sequences),
        "text_max_characters": None,
        "local_support_encoding": "exact_id_prefix_tree",
        "collaboration_request_excludes_decoded_none": True,
        "collaboration_request_requires_nonblank_non_sentinel": True,
    }


def answer_constraint(labels):
    """Exactly <think>free text</think><answer>LABEL</answer>.

    The tags are an output format, not a claim that this is a reasoning model.
    The summary is free text with no ASCII, language or length gate; the total
    generation budget bounds it. The final label is still an exact enum.
    """
    labels = tuple(labels)
    if not labels or any(not isinstance(x, str) or not x for x in labels):
        raise ValueError("answer constraints require supplied option labels")
    grammar = "\n".join(
        [
            'root ::= "<think>" summary "</think>" "<answer>" label "</answer>"',
            # Any run of characters that cannot open a tag, so the summary can
            # never contain a nested or stray '<'.
            r"summary ::= summary_character+",
            r"summary_character ::= [^<>]",
            "label ::= " + " | ".join(_literal(x) for x in labels),
        ]
    )
    return {
        "version": VERSION,
        "stage": "answer",
        "grammar": grammar,
        "structure": "think_then_answer_tags",
        "labels": list(labels),
    }


def validate_constraint(value):
    if (
        not isinstance(value, dict)
        or value.get("version") not in REPLAY_VERSIONS
        or value.get("stage") not in ("contract", "answer")
        or not isinstance(value.get("grammar"), str)
        or not value["grammar"]
    ):
        raise ValueError("unknown/missing action constraint specification")
    return value


@lru_cache(maxsize=8)
def _compiler(tokenizer, vocab_size):
    import xgrammar as xg

    # Exactly the non-Mistral vLLM 0.11 XgrammarBackend tokenizer convention.
    info = xg.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
    return xg.GrammarCompiler(info, max_threads=8)


def _matcher(tokenizer, vocab_size, specification):
    import xgrammar as xg

    grammar = validate_constraint(specification)["grammar"]
    return xg.GrammarMatcher(_compiler(tokenizer, vocab_size).compile_grammar(grammar))


_MASK_CACHE = _OrderedDict()
_MASK_LOCK = _threading.Lock()
_MASK_CAPACITY = 4096


def _mask_key(vocab_size, token_ids, specification):
    return (int(vocab_size), tuple(int(x) for x in token_ids), specification["grammar"])


def sequence_token_mask(tokenizer, vocab_size, token_ids, specification):
    """Cached: a (token sequence, grammar) pair always yields the same support."""
    key = _mask_key(vocab_size, token_ids, specification)
    with _MASK_LOCK:
        words = _MASK_CACHE.get(key)
        if words is not None:
            _MASK_CACHE.move_to_end(key)
    if words is not None:
        return _unpack_words(words, vocab_size, token_ids)
    words = _sequence_token_words(tokenizer, vocab_size, token_ids, specification)
    with _MASK_LOCK:
        _MASK_CACHE[key] = words
        while len(_MASK_CACHE) > _MASK_CAPACITY:
            _MASK_CACHE.popitem(last=False)
    return _unpack_words(words, vocab_size, token_ids)


def _cache_words(tokenizer, vocab_size, token_ids, specification):
    """Compute and cache packed support words; returns nothing large."""
    key = _mask_key(vocab_size, token_ids, specification)
    with _MASK_LOCK:
        if key in _MASK_CACHE:
            return None
    words = _sequence_token_words(tokenizer, vocab_size, token_ids, specification)
    with _MASK_LOCK:
        _MASK_CACHE[key] = words
        while len(_MASK_CACHE) > _MASK_CAPACITY:
            _MASK_CACHE.popitem(last=False)
    return None


def precompute_sequence_masks(tokenizer, vocab_size, jobs, workers=16):
    """Fill the cache for many (token_ids, specification) pairs in parallel.

    xgrammar releases the GIL inside mask filling, so threads scale on CPU.
    """
    from concurrent.futures import ThreadPoolExecutor

    pending = [
        (ids, spec) for ids, spec in jobs if _mask_key(vocab_size, ids, spec) not in _MASK_CACHE
    ]
    if not pending:
        return 0
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(pending)))) as pool:
        list(pool.map(lambda job: _cache_words(tokenizer, vocab_size, *job), pending))
    return len(pending)


def _words_to_bool(words, vocab_size):
    """uint32 xgrammar bitmask rows -> bool[rows, vocab]; bit j of word k is token 32k+j.

    np.unpackbits(little) on the little-endian byte view gives exactly that order
    and is ~3800x faster than per-token fancy indexing (identical result).
    """
    import numpy as np

    words = np.ascontiguousarray(words, dtype=np.uint32)
    bits = np.unpackbits(words.view(np.uint8), axis=1, bitorder="little")
    return bits[:, :vocab_size].astype(np.bool_)


def _unpack_words(words, vocab_size, token_ids):
    import torch

    mask = _words_to_bool(words, vocab_size)
    ids = [int(x) for x in token_ids]
    if not all(mask[i, token] for i, token in enumerate(ids)):
        raise ValueError("grammar acceptance and generated support mask disagree")
    return torch.from_numpy(mask)


def _sequence_token_words(tokenizer, vocab_size, token_ids, specification):
    """xgrammar packed legal-support words at each actual prefix (uint32 rows)."""
    import numpy as np
    import xgrammar as xg

    matcher = _matcher(tokenizer, vocab_size, specification)
    ids = [int(x) for x in token_ids]
    packed = xg.allocate_token_bitmask(len(ids), vocab_size)
    for position, token in enumerate(ids):
        if matcher.is_terminated():
            raise ValueError("sample contains tokens after the constrained stop token")
        matcher.fill_next_token_bitmask(packed, position)
        if not matcher.accept_token(token):
            raise ValueError(f"sampled token {position} is outside its declared grammar")
    return packed.numpy().view(np.uint32).copy()


def _sequence_token_mask(tokenizer, vocab_size, token_ids, specification):
    """CPU legal-support masks at each actual prefix, including the stop token."""
    import numpy as np
    import torch
    import xgrammar as xg

    matcher = _matcher(tokenizer, vocab_size, specification)
    ids = [int(x) for x in token_ids]
    packed = xg.allocate_token_bitmask(len(ids), vocab_size)
    for position, token in enumerate(ids):
        if matcher.is_terminated():
            raise ValueError("sample contains tokens after the constrained stop token")
        matcher.fill_next_token_bitmask(packed, position)
        if not matcher.accept_token(token):
            raise ValueError(f"sampled token {position} is outside its declared grammar")
    words = packed.numpy().view(np.uint32)
    mask = _words_to_bool(words, vocab_size)
    if not all(mask[i, token] for i, token in enumerate(ids)):
        raise ValueError("grammar acceptance and generated support mask disagree")
    return torch.from_numpy(mask)


def apply_replay_constraint(rows, labels, model, sampling):
    """Differentiable masking BEFORE normalization; never mutate autograd logits."""
    constraint = sampling.get("constraint") if sampling else None
    if constraint is None:
        return rows
    tokenizer = getattr(model, "_coview_constraint_tokenizer", None)
    if tokenizer is None:
        raise ValueError("constrained replay requires the original policy tokenizer")
    support = sequence_token_mask(
        tokenizer, rows.shape[-1], labels.detach().cpu().tolist(), constraint
    )
    return rows.masked_fill(~support.to(rows.device), float("-inf"))


class GrammarLogitsProcessor:
    """HF single-sequence generation; exactly the grammar used by native vLLM."""

    def __init__(self, tokenizer, vocab_size, prompt_length, specification):
        import xgrammar as xg

        self.matcher = _matcher(tokenizer, vocab_size, specification)
        self.packed = xg.allocate_token_bitmask(1, vocab_size)
        self.prompt_length, self.accepted = prompt_length, 0
        self.vocab_size = vocab_size

    def __call__(self, input_ids, scores):
        import numpy as np
        import torch

        if scores.shape != (1, self.vocab_size):
            raise ValueError("HF grammar processor requires one exact vocabulary row")
        generated = input_ids[0, self.prompt_length :].tolist()
        for token in generated[self.accepted :]:
            if not self.matcher.accept_token(int(token)):
                raise ValueError("HF sampled token was outside its declared grammar")
        self.accepted = len(generated)
        self.matcher.fill_next_token_bitmask(self.packed, 0)
        indices = np.arange(self.vocab_size)
        words = self.packed.numpy().view(np.uint32)[0]
        support = ((words[indices // 32] >> (indices % 32)) & 1).astype(np.bool_)
        return scores.masked_fill(
            ~torch.from_numpy(support).to(scores.device)[None, :], float("-inf")
        )
