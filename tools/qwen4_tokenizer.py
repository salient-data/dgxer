"""dgxer's own converter from Qwen4's tiktoken BPE file to a Hugging Face `tokenizer.json`, for dgx-serve-cuda
`--tokenizer` with a `DGX_MODEL=qwen4` build.

Inputs, all read from the checkpoint directory as data:
- `tiktoken.model`: one "base64(bytes) rank" line per token, ranks 0..N-1.
- `tokenizer_config.json`: the names and special flags of the added tokens.
- `tokenization_qwen4.py`: only the string literal assigned to `pat_str` (the pre-tokenize regex). The file is
  parsed with `ast.parse` and that one literal is read; nothing in it is imported or run. Without exactly one such
  literal, the converter stops with one line.

What it writes (OUT_DIR):
- tokenizer.json: BPE over byte-level symbols. vocab = the tiktoken ranks; merges derived from the ranks
  (each multi-byte token whose own bytes rank-merge back to it: the last pair merged is its merge, in the token's
  rank order; tokens that do not merge back to themselves get none); ignore_merges true (tiktoken looks a whole
  pre-token piece up first); no normalizer (tiktoken does no NFC); the 276 special slots (ids N..N+275) as added
  tokens: names and special flags from tokenizer_config.json, the rest '<|reserved_token_ID|>' with special true.
- tokenizer-data.json: the same with no added tokens, for text that must be tokenized with special tokens as data.
- convert.txt: counts (vocab, merges, tokens with no two-part merge, added tokens) and the outputs' sha256.

Usage: python3 -I -B tools/qwen4_tokenizer.py <CHECKPOINT_DIR> <OUT_DIR>
Standard library only.
"""

import ast
import base64
import hashlib
import json
import sys
from pathlib import Path

SPECIAL_SLOTS = 276   # num_reserved_special_tokens in tokenization_qwen4.py: 248044 + 276 = config vocab_size


def pattern_from(path):
    """The pre-tokenize regex: the one string literal assigned to `pat_str` in `path`, read with `ast.parse`.
    Adjacent string literals are one constant to the parser. Exits with one line when there is not exactly one."""
    try:
        tree = ast.parse(path.read_text(), filename=str(path))
    except (OSError, SyntaxError, ValueError) as e:
        sys.exit(f'{path}: cannot parse it for pat_str ({type(e).__name__}): a Qwen4 checkpoint directory has this file')
    found = [n.value.value for n in ast.walk(tree)
             if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'pat_str' for t in n.targets)
             and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)]
    if len(found) != 1:
        sys.exit(f'{path}: expected one string literal assigned to pat_str, found {len(found)}')
    return found[0]


def byte_level_alphabet() -> dict[int, str]:
    """Return the byte-level alphabet used by byte-level BPE tokenizer.json files:
    printable bytes map to themselves, the rest are shifted to 256 and up, in byte order."""
    same = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    alphabet = {}
    extra = 0
    for b in range(256):
        if b in same:
            alphabet[b] = chr(b)
        else:
            alphabet[b] = chr(256 + extra)
            extra += 1
    return alphabet


def rank_merge(token, ranks):
    """tiktoken's byte-pair merge of a token's own bytes with no whole-piece lookup: start from single bytes, merge
    the adjacent pair whose concatenation has the lowest rank (leftmost on ties), until no pair is a token. Returns
    the final parts and the last pair merged. A token reachable by merging ends as [token]; its last merged pair is
    its merge. The pair's parts may rank above the token: restricting them to lower ranks drops merges, and some
    vocab entries then no longer encode to their own ids."""
    parts = [token[i:i + 1] for i in range(len(token))]
    last = None
    while len(parts) > 1:
        best, at = None, -1
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best is None or r < best):
                best, at = r, i
        if best is None:
            break
        last = (parts[at], parts[at + 1])
        parts[at:at + 2] = [parts[at] + parts[at + 1]]
    return parts, last


def main():
    if len(sys.argv) != 3:
        sys.exit('usage: python3 -I -B tools/qwen4_tokenizer.py <CHECKPOINT_DIR> <OUT_DIR>')
    ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
    tik, cfg = ckpt / 'tiktoken.model', ckpt / 'tokenizer_config.json'
    pattern = pattern_from(ckpt / 'tokenization_qwen4.py')
    ranks = {}
    for line in tik.read_text().splitlines():
        if not line:
            continue
        b64, r = line.split()
        ranks[base64.b64decode(b64)] = int(r)
    n = len(ranks)
    assert sorted(ranks.values()) == list(range(n)), 'ranks are not 0..N-1'
    enc = byte_level_alphabet()
    sym = lambda b: ''.join(enc[x] for x in b)
    vocab = {sym(b): r for b, r in ranks.items()}
    assert len(vocab) == n
    merges, unmerged = [], []
    for b, r in sorted(ranks.items(), key=lambda kv: kv[1]):
        if len(b) < 2:
            continue
        parts, last = rank_merge(b, ranks)
        if parts != [b]:
            unmerged.append(r)
            continue
        merges.append(f'{sym(last[0])} {sym(last[1])}')
    conf = json.loads(cfg.read_text())['added_tokens_decoder']
    known = {int(k): v for k, v in conf.items()}
    added = []
    for i in range(n, n + SPECIAL_SLOTS):
        k = known.get(i)
        added.append({'id': i, 'content': k['content'] if k else f'<|reserved_token_{i}|>', 'single_word': False,
                      'lstrip': False, 'rstrip': False, 'normalized': False,
                      'special': bool(k['special']) if k else True})
    assert set(known) <= {a['id'] for a in added}, 'tokenizer_config names an id outside the special slots'
    bl = {'type': 'ByteLevel', 'add_prefix_space': False, 'trim_offsets': False, 'use_regex': False}
    tok = {
        'version': '1.0', 'truncation': None, 'padding': None, 'added_tokens': added, 'normalizer': None,
        'pre_tokenizer': {'type': 'Sequence', 'pretokenizers': [
            {'type': 'Split', 'pattern': {'Regex': pattern}, 'behavior': 'Isolated', 'invert': False}, bl]},
        'post_processor': bl, 'decoder': bl,
        'model': {'type': 'BPE', 'dropout': None, 'unk_token': None, 'continuing_subword_prefix': '',
                  'end_of_word_suffix': '', 'fuse_unk': False, 'byte_fallback': False, 'ignore_merges': True,
                  'vocab': vocab, 'merges': merges},
    }
    out.mkdir(parents=True, exist_ok=True)
    full = json.dumps(tok, ensure_ascii=False, separators=(',', ':')).encode()
    tok['added_tokens'] = []
    data = json.dumps(tok, ensure_ascii=False, separators=(',', ':')).encode()
    (out / 'tokenizer.json').write_bytes(full)
    (out / 'tokenizer-data.json').write_bytes(data)
    lines = [f'vocab {n}', f'merges {len(merges)}', f'multi-byte tokens with no two-part merge {len(unmerged)}: '
             f'{unmerged[:20]}{" ..." if len(unmerged) > 20 else ""}',
             f'added tokens {len(added)} (named {len(known)}, special {sum(a["special"] for a in added)})',
             f'tokenizer.json sha256 {hashlib.sha256(full).hexdigest()}',
             f'tokenizer-data.json sha256 {hashlib.sha256(data).hexdigest()}']
    (out / 'convert.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
