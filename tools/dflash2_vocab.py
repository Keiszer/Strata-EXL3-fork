"""Build a Qwen Flash Next DFlash2 proposal vocabulary from the target tokenizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct

from strata_tokenizer import UNICODE_TO_BYTE

ROOT = Path(__file__).resolve().parents[1]
# Text generation, code completion, reasoning and tool protocol markers only.
SPECIAL = set("""<|endoftext|> <|im_start|> <|im_end|> <tool_call> </tool_call>
<|fim_prefix|> <|fim_middle|> <|fim_suffix|> <|fim_pad|> <|repo_name|> <|file_sep|>
<tool_response> </tool_response> <think> </think>""".split())
TECH = set("""sql mysql sqlite postgresql mariadb redis nginx django varchar bigint
boolean github gitlab ubuntu debian fedora llvm cmake ninja numpy pandas pytest
javascript typescript python bash mongodb docker kubernetes regex async await
parser runtime backend frontend tokenizer whitespace config json yaml regex
mutex malloc iterable iterator hashmap deque coroutine filesystem regexes
linux unix http https localhost utf ascii unicode dockerfile rocm hip cuda""".split())


def relevant(raw: bytes, in_base: bool, words: set[str]) -> bool:
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if not s or any(not c.isprintable() and c not in "\r\n\t" for c in s):
        return False
    if not s.isascii():
        # English typography, mathematical operators, arrows and code diagrams.
        return all(c.isascii() or c in "‘’“”–—…•·°±×÷πλμ" or
                   0x2190 <= ord(c) <= 0x22FF or 0x2500 <= ord(c) <= 0x259F
                   for c in s)
    w = s.strip()
    # Keep English/code corpus tokens, punctuation and whitespace, identifier
    # fragments, acronyms and camelCase. This is a heuristic on BPE pieces.
    return (in_base or not w.isalpha() or len(w) <= 3 or w.isupper() or
            any(c.isupper() for c in w[1:]) or w.lower() in words or w.lower() in TECH)


def build(tokenizer: Path, base: Path, dictionary: Path) -> list[int]:
    spec = json.loads(tokenizer.read_text(encoding="utf-8"))
    vocab = spec["model"]["vocab"]
    special = {t["content"]: t["id"] for t in spec["added_tokens"]}
    if len(vocab) != 248044 or special.get("<|im_end|>") != 248046 or not SPECIAL <= special.keys():
        raise ValueError("expected the Qwen Flash Next tokenizer with its text and code markers")
    seed = {i for i, in struct.iter_unpack("<i", base.read_bytes())}
    words = {line.strip().lower() for line in dictionary.read_text(encoding="utf-8").splitlines()}
    ids = {special[t] for t in SPECIAL}
    for piece, i in vocab.items():
        raw = bytes(UNICODE_TO_BYTE[c] for c in piece)
        if relevant(raw, i in seed, words):
            ids.add(i)
    if min(ids) < 0 or max(ids) >= 248320:
        raise ValueError("token ID outside the target head")
    return sorted(ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--base", type=Path, default=ROOT / "data/draft_vocab_en.bin")
    parser.add_argument("--dictionary", type=Path, default=Path("/usr/share/dict/words"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ids = build(args.tokenizer, args.base, args.dictionary)
    args.out.write_bytes(struct.pack(f"<{len(ids)}i", *ids))
    print(f"Kept {len(ids):,} of 248,320 token IDs ({len(ids)/248320:.1%})")
