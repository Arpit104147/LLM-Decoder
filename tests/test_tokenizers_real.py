"""
The tracer's tokenizer against llama.cpp's, using the real vocabulary of a model you have.

Only the tokenizer settings are read from the model: they are copied into a tiny throw-away llama model, so even a
huge model is checked in seconds. The texts are a fixed list, the model's own special tokens and random strings.

  python test_tokenizers_real.py MODEL.gguf [MODEL.gguf ...]        (does nothing without a model)
  PORT=8160 python test_tokenizers_real.py MODEL.gguf               (to run several at once)
"""
import os
import random
import sys
from pathlib import Path

import numpy as np
import gguf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_trace_arch as ta                                        # also puts the project folder on the path
import gguf_core as core

ta.PORT = int(os.environ.get("PORT", 8155))
PIECES = [" ", "  ", "        ", "\n", "\n\n", "\t", "\r\n", "a", "the", " The", "HTTP", "Server", "e", "é", "ß", "ø", "中", "文",
          "タ", "ก", "ह", "ि", "😀", "👍🏽", "0", "1", "23", "4567", "'", "'s", "'LL", "n't", ".", ",", "!", "?", "-",
          "_", "=", "+", "(", ")", "[", "]", "{", "}", "<", ">", "|", "/", "\\", "\"", "`", "#", "$", "%", "&", "*", "@",
          "~", "^", ":", ";", "…", "—", "“", "”", "\u00a0", "\u3000", "²", "½", "Ⅻ", "٣"]


def texts(meta, n=400):
    rng = random.Random(7)
    special = [t for t, ty in zip(meta["tokenizer.ggml.tokens"], meta.get("tokenizer.ggml.token_type") or []) if ty in (3, 4) and t]
    out = list(ta.TEXTS)
    out += [f"{a}Hi {b} there{a}\n" for a, b in zip(special[:40], special[1:41])]
    out += ["".join(rng.choice(PIECES) for _ in range(rng.randint(1, 30))) for _ in range(n)]
    return out


def check_model(path):
    reader = core.open_gguf(path)[0]
    meta = core.read_metadata(reader)
    name = f"{path.name[:38]} ({meta.get('tokenizer.ggml.model')}/{meta.get('tokenizer.ggml.pre')})"
    tiny = ta.TMP / f"tok_{path.stem[:60]}.gguf"
    w = gguf.GGUFWriter(str(tiny), "llama")
    for key, value in (("block_count", 1), ("context_length", 2048), ("embedding_length", 32), ("feed_forward_length", 32),
                       ("attention.head_count", 2), ("attention.head_count_kv", 2)):
        w.add_uint32(f"llama.{key}", value)
    w.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    for key, field in reader.fields.items():
        if key.startswith("tokenizer.ggml."):
            core._copy_kv(w, key, field)
    n = len(meta["tokenizer.ggml.tokens"])
    for tname, shape in (("token_embd.weight", (n, 32)), ("output_norm.weight", (32,)), ("blk.0.attn_norm.weight", (32,)),
                         ("blk.0.attn_q.weight", (32, 32)), ("blk.0.attn_k.weight", (32, 32)), ("blk.0.attn_v.weight", (32, 32)),
                         ("blk.0.attn_output.weight", (32, 32)), ("blk.0.ffn_norm.weight", (32,)), ("blk.0.ffn_gate.weight", (32, 32)),
                         ("blk.0.ffn_up.weight", (32, 32)), ("blk.0.ffn_down.weight", (32, 32))):
        w.add_tensor(tname, np.full(shape, 0.1, np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    tok = ta.tc.make_tokenizer(meta)
    bad_enc, bad_bos, bad_dec, cases = [], [], [], texts(meta)
    with ta.Server(tiny):
        for s in cases:
            theirs = ta.post("/tokenize", {"content": s, "add_special": False, "parse_special": True})["tokens"]
            mine = tok.encode(s)
            if mine != theirs:
                bad_enc.append((s, mine[:10], theirs[:10]))
        for s in cases[:5]:                       # the start-of-text token the model expects in front of a prompt
            theirs = ta.post("/tokenize", {"content": s, "add_special": True, "parse_special": True})["tokens"]
            if ta.tc.prompt_ids(tok, s) != theirs:
                bad_bos.append((s[:20], ta.tc.prompt_ids(tok, s)[:4], theirs[:4]))
        for s in cases[:25]:
            ids = tok.encode(s, special=False)
            theirs = ta.post("/detokenize", {"tokens": ids})["content"]
            if tok.decode(ids) != theirs:
                bad_dec.append((s, tok.decode(ids)[:40], theirs[:40]))
    ta.check(not bad_enc, f"{name}: same tokens as llama.cpp on {len(cases) - len(bad_enc)}/{len(cases)} texts"
             + (f"  first mismatch: {bad_enc[0]!r}" if bad_enc else ""))
    ta.check(not bad_bos, f"{name}: same start token" + (f"  {bad_bos[0]!r}" if bad_bos else ""))
    ta.check(not bad_dec, f"{name}: tokens turn back into the same text" + (f"  {bad_dec[0]!r}" if bad_dec else ""))


def main():
    for arg in sys.argv[1:]:
        try:
            check_model(Path(arg))
        except Exception as e:
            ta.check(False, f"{Path(arg).name}: {type(e).__name__}: {str(e)[:300]}")
    print(f"\n{ta.ok} passed, {ta.fail} failed")
    sys.exit(1 if ta.fail else 0)


if __name__ == "__main__":
    main()
