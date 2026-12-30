"""
The Study view's data (header only, nothing extracted): overview, storage, layers, values, tokenizer, maths, and the
server's endpoints, on tiny models written here.

    python tests/test_study.py
"""
import json
import threading
import sys
from pathlib import Path

import gguf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import test_trace_arch as ta          # noqa: E402
import app as server                  # noqa: E402
import gguf_core as core              # noqa: E402
import study_core as sc               # noqa: E402
import trace_core as tc               # noqa: E402

ok = fail = 0


def check(cond, msg):
    global ok, fail
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    ok, fail = ok + bool(cond), fail + (not cond)


def make(name):
    path = ta.TMP / f"{name}.gguf"
    ta.write_model(ta.FAMILIES[name], path)
    return str(path)


# rows printed by llama.cpp's own qwen4exp_ple_rows (compiled from src/models/qwen4exp.cpp) for these settings:
# (token, the two tokens before it, oldest first) -> rows
PLE = {"n": 3, "per_gram": 2, "eos": 2, "multipliers": [11400714819323198485, 14029467366897019727, 1609587929392839161],
       "offsets": [0, 100, 200, 300], "sizes": [97, 89, 83, 79]}
PLE_ROWS = [((5, [7, 9]), [52, 179, 277, 355]), ((123456, [2, 9]), [51, 119, 206, 358]), ((40, [41, 2]), [71, 149, 205, 308]),
            ((7, [None, None]), [57, 132, 216, 350]), ((2, [5, 6]), [32, 160, 216, 364])]


def write_ngram_model(path):
    toks, types, merges = ta.byte_vocab()
    rng = np.random.default_rng(1)
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_uint32("qwen4exp.block_count", 2)
    w.add_uint32("qwen4exp.embedding_length", 16)
    w.add_uint32("qwen4exp.embedding_length_per_layer_input", 4)
    w.add_uint32("qwen4exp.ple.ngram_size", PLE["n"])
    w.add_uint32("qwen4exp.ple.heads_per_ngram", PLE["per_gram"])
    w.add_uint32("qwen4exp.ple.eos_token_id", len(toks) - 1)
    w.add_array("qwen4exp.ple.layers", [1])
    for key, values in (("layer_multipliers", PLE["multipliers"]), ("head_offsets", PLE["offsets"]), ("head_vocab_sizes", PLE["sizes"])):
        w.add_key_value(f"qwen4exp.ple.{key}", values, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-2")
    w.add_token_list(toks)
    w.add_token_types(types)
    w.add_token_merges(merges)
    table = rng.standard_normal((379, 4)).astype(np.float32)
    Wk = rng.standard_normal((8, 16)).astype(np.float32)
    w.add_tensor("per_layer_token_embd.weight", table)
    w.add_tensor("blk.1.ple_key.weight", Wk)
    w.add_tensor("blk.1.ple_value.weight", Wk * 2)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return table, Wk, len(toks) - 1


def ngram_checks(post):
    got = [sc.ple_rows(PLE, t, p)[0] for (t, p), _r in PLE_ROWS]
    check(got == [r for _c, r in PLE_ROWS], "n-gram hash gives llama.cpp's rows, including end-token and start-of-text cuts")
    path = ta.TMP / "ngram.gguf"
    table, Wk, eos = write_ngram_model(path)
    r = post("/api/study/ngram", path=str(path), text="the tattoo")
    check(r.status_code == 200, "n-gram explorer answers" + ("" if r.status_code == 200 else f": {r.json}"))
    r = r.json
    h = {**PLE, "eos": eos}
    ids = [t["id"] for t in r["tokens"]]
    want = sc.ple_rows(h, ids[2], ids[0:2])[0]
    item = r["tokens"][2]
    e = table[want].reshape(-1)
    check(item["rows"] == want and np.allclose(item["values"], table[want], rtol=1e-3), "rows and their stored values")
    check(np.isclose(item["key"]["norm"], np.linalg.norm(Wk @ e), rtol=1e-3) and item["value"]["size"] == 8, "key and value projections")
    check(r["tokens"][0]["groups"][0]["cut"] and not r["tokens"][2]["groups"][1]["cut"], "a window before the start is marked")
    check(post("/api/study/ngram", path=str(ta.TMP / "llama.gguf"), text="x").status_code == 400, "a model without the table is refused")


def film_checks():
    path = str(ta.TMP / "qwen3moe.gguf")
    r = sc.film_values(path, "the tattoo sat")
    model, tok, _meta = tc.load_file(path)
    st, rec = tc.State(model.n_layer), tc.Recorder()
    ids = [t["id"] for t in r["tokens"]]
    lg = model.logits(model.forward(ids, st, rec))[-1]
    check(r["top"][0][0] == tok.piece(int(np.argmax(lg))), "film: the likeliest next token is the model's")
    a = r["layers"][0]["attention"]
    check(len(a) == len(ids) and np.isclose(sum(w for _i, w in a), 1, atol=0.01), "film: attention weights of the last token add to 1")
    check(r["layers"][0]["experts"]["ids"] == [int(x) for x in rec.cols["moe0_ids"][0][-1]], "film: the experts the run chose")
    r = sc.film_values(str(ta.TMP / "llama.gguf"), "one tree")
    check(len(r["layers"][1]["neurons"]) == 14 and len(r["embedding"][0]) == 24, "film: firing neurons and starting vectors")


def main():
    core.WORKSPACES = ta.TMP / "workspaces"            # generated code and scores go next to it, not into the project
    core.WORKSPACES.mkdir()
    path = make("qwen3moe")
    o = sc.overview(path)
    size = Path(path).stat().st_size
    check(o["architecture"] == "qwen3moe" and len(o["layers"]) == o["n_layers"] == 4, "overview: architecture and layers")
    check(sum(t["n"] for t in sc.open_model(path)["tensors"].values()) == o["params"], "overview: weight count")
    stored = sum(g["bytes"] for g in o["storage"]["by_group"])
    check(stored == sum(t["bytes"] for t in o["storage"]["by_type"]) and 0 < stored <= size, "storage adds up by part and by format")
    check(all(g["group"] != "other" for g in o["storage"]["by_group"]), "every tensor has a description")
    check(o["layers"][0]["kinds"] == ["attention", "MoE MLP"] and o["layers"][0]["state"], "layer kinds and what it remembers")

    model, tok, _meta = tc.load_file(path)
    text = "the tattoo sat on one seed"
    r = sc.tokenize(path, text)
    check(r["ids"] == tok.encode(text), "tokens are the engine's tokens")
    check([i for p in r["pieces"] for i in p["ids"]] == r["ids"], "step-by-step pieces give the same ids")

    v = sc.peek(path, "blk.1.attn_q.weight", row=3)
    check(np.allclose(v["values"][0], model.T["blk.1.attn_q.weight"][3, :len(v["values"][0])], rtol=1e-3),
          "values window shows the stored numbers")
    v = sc.peek(path, "blk.0.ffn_up_exps.weight")
    check(v["slice"] == [0] and np.allclose(v["values"][0], model.T["blk.0.ffn_up_exps.weight"][0][0, :10], rtol=1e-3),
          "values of the first expert of a 3D tensor")
    v = sc.peek(path, "blk.0.ffn_up_exps.weight", row=1, column=3, indices=[1])
    check(np.array_equal(v["values"][0], model.T["blk.0.ffn_up_exps.weight"][1][1, 3:13])
          and v["offset"] > 0 and v["shard"] == Path(path).name, "arbitrary expert, row and column with storage coordinates")
    v = sc.peek(path, "output_norm.weight")
    check(v["n_rows"] == 1 and len(v["values"]) == 1, "values of a 1D tensor")

    p = sc.pipeline(path)
    kinds = [op["kind"] for op in p["types"][0]["ops"]]
    check(kinds == ["norm", "qkv", "rope", "attend", "attnout", "add", "norm", "router", "experts", "add"],
          "the maths walks the layer in order")
    refs = [t["name"] for ty in p["types"] for op in ty["ops"] for t in op["tensors"]]
    check(refs and all(n in sc.open_model(path)["tensors"] for n in refs), "every tensor named in the maths is in the file")

    for name in ("llama", "mamba2", "nemotron_h", "lfm3", "deepseek3", "jamba"):
        try:
            x = make(name)
            sc.overview(x), sc.pipeline(x), sc.tokenize(x, "the cat")
            check(True, f"{name}: study data builds")
        except Exception as e:
            check(False, f"{name}: {type(e).__name__}: {e}")
    check("rope" not in [op["kind"] for ty in sc.pipeline(str(ta.TMP / "nemotron_h.gguf"))["types"] for op in ty["ops"]],
          "no position rotation is shown for a model without it")

    c = server.app.test_client()
    post = lambda url, **b: c.post(url, data=json.dumps(b), content_type="application/json")
    r = post("/api/study/open", path=path)
    check(r.status_code == 200 and r.json["overview"]["code"]["supported"], "open a model file")
    check(post("/api/study/open", path=str(ta.TMP / "nothing.gguf")).status_code == 400, "a missing file is refused")
    check(post("/api/study/open", path=__file__).status_code == 400, "a file that isn't a model is refused")
    check(post("/api/study/tokenize", path=path, text="one tree").json["ids"], "tokenize through the server")
    check(post("/api/study/tensor", path=path, name="nope").status_code == 400, "an unknown tensor is refused")
    r = post("/api/study/code", path=path).json
    f = Path(r["file"])
    check(f.is_file() and ta.TMP in f.parents and "def moe(" in r["code"], "generated code is returned and saved")
    native = post("/api/study/code", path=path, mode="native").json
    check("llama-server" in native["code"] and Path(native["file"]).is_file(), "native runner is available separately")
    events = []
    live = sc.live_path(path, "one tree", max_new=1, emit=events.append, log=lambda _: None)
    route = [e for e in events if e["event"] == "layer"]
    check([e["layer"] for e in route] == [0, 1, 2, 3] and route[0]["points"][-1]["experts"],
          "live graph visits real layers and reports the chosen experts")
    starts = [e for e in events if e["event"] == "layer_start"]
    check([e["layer"] for e in starts] == [0, 1, 2, 3] and events.index(starts[0]) < events.index(route[0]),
          "a live layer highlights before its recorded measurements arrive")
    pred = sc.live_probe(path, live["probe"], len(events[0]["tokens"]) - 1, 3, 1, log=lambda _: None)
    check(pred["candidates"][0]["id"] == events[-1]["candidates"][0]["id"], "last layer probe agrees with the output head")
    copy = sc.export_original(path, log=lambda _: None)
    check((Path(copy["path"]) / Path(path).name).read_bytes() == Path(path).read_bytes(), "original export preserves all file bytes")
    check(isinstance(c.get("/api/study/models").json, list), "list of models on this computer")
    ngram_checks(post)
    film_checks()
    stop = threading.Event()
    stopped = sc.live_path(path, "one tree", max_new=8, cancel=stop, log=lambda _: None,
                           emit=lambda e: stop.set() if e["event"] == "prediction" else None)
    check(stopped["stop_reason"] == "cancelled" and stopped["generated_tokens"] == 1 and stopped["probe"],
          "stopping returns the partial reply and the completed layer states")

    # Architecture tab output completeness: max_new=4 metadata, UTF-8 final=True flush, higher token limit,
    # strict JSON NDJSON stream, and probing a non-attention/non-MoE MLP-only layer (nemotron_h layer 1).
    ev4 = []
    full4 = sc.live_path(path, "one tree", max_new=4, mode="completion", emit=ev4.append, log=lambda _: None)
    preds4 = [e for e in ev4 if e["event"] == "prediction"]
    check(full4["stop_reason"] in ("limit", "eos") and len(preds4) >= 1
          and full4["generated_tokens"] == len(full4["generated_ids"])
          and preds4[-1]["final"] is True
          and preds4[-1]["token_id"] is not None
          and full4["processed_positions"] >= full4["prompt_tokens"],
          "live_path emits complete final prediction metadata, generated_ids and processed_positions")
    if full4["stop_reason"] == "limit":
        check(full4["generated_tokens"] == 4 and full4["processed_positions"] == full4["prompt_tokens"] + 3,
              "4-token run returns all 4 tokens and exact residual count (prompt + 3)")

    # Trailing incomplete UTF-8 byte token is flushed with U+FFFD rather than silently dropped
    raw_tok = sc.get_tokenizer(sc.open_model(path))
    incomplete_id = next((i for i, t in enumerate(raw_tok.tokens) if t == "\xc3" or (raw_tok.types[i] == 1 and len(t.encode("latin-1", "ignore")) == 1 and raw_tok.decode([i], final=False) == "")), None)
    if incomplete_id is None:
        check(raw_tok.decode([0], final=True) == raw_tok.decode([0], final=False), "UTF-8 decode handles final=True cleanly")
    else:
        check(raw_tok.decode([incomplete_id], final=True) == "\ufffd" and raw_tok.decode([incomplete_id], final=False) == "",
              "final=True flushes trailing incomplete UTF-8 bytes instead of dropping them")

    # API accepts tokens=128 (up to 256) and streams strict allow_nan=False NDJSON
    started_job = post("/api/study/path", path=path, text="one tree", mode="completion", tokens=128)
    check(started_job.status_code == 200 and "job" in started_job.json, "POST /api/study/path accepts tokens=128")
    stream_resp = c.get(f"/api/jobs/{started_job.json['job']}/events")
    lines = [ln for ln in stream_resp.get_data(as_text=True).splitlines() if ln.strip()]
    parsed_packets = [json.loads(ln, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))) for ln in lines]
    check(parsed_packets and parsed_packets[-1]["status"] == "done" and parsed_packets[-1]["result"]["generated_tokens"] >= 1,
          "GET /api/jobs/<id>/events streams valid non-NaN NDJSON to completion")

    # Non-attention / non-MoE MLP-only layer (nemotron_h layer 1) emits empty points[] yet stays probeable
    nh_path = str(ta.TMP / "nemotron_h.gguf")
    nh_events = []
    nh_live = sc.live_path(nh_path, "one tree", max_new=1, mode="completion", emit=nh_events.append, log=lambda _: None)
    nh_layer1 = next(e for e in nh_events if e["event"] == "layer" and e["layer"] == 1)
    nh_probe = sc.live_probe(nh_path, nh_live["probe"], nh_live["prompt_tokens"] - 1, 1, 1, log=lambda _: None)
    check(nh_layer1["points"] == [] and len(nh_probe["candidates"]) == 5,
          "MLP-only layer with no attention/MoE points can still be probed via processed_positions")

    print(f"\n{ok} passed, {fail} failed")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
