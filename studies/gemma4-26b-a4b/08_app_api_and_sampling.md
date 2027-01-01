# 08 — Flask Study API, Generated Code, Cluster Bundle & Advanced Sampling

**Sources:** [b08_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b08_raw.json) (`19 PASS, 1 WARN, 0 FAIL`, `15.57 s`) & [b09_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b09_raw.json) (`8 PASS, 0 WARN, 0 FAIL`, `160.52 s`).

## Flask Study API (Battery 08)
- `GET /`: HTTP `200` (`6.7 ms`).
- `GET /api/workspaces`: HTTP `200` (`0.9 ms`).
- `GET /api/study/models`: HTTP `200` (`7.2 ms`, discovered local LM Studio models).
- `POST /api/study/open` (`gemma4`): HTTP `200` (`2,002 ms`).
- `POST /api/study/tokenize` (`"Hello नमस्ते 🚀"`): HTTP `200` (`293 ms`).
- `POST /api/study/film/input`: HTTP `200` (`3.7 ms`).
- `POST /api/study/tensor` (`blk.0.attn_q.weight`, `blk.29.layer_output_scale.weight`): HTTP `200` (`0.9–1.4 ms`).
- Negative tests (`DOES_NOT_EXIST`, `/nonexistent/model.gguf`): clean HTTP `400` (`0.6–0.7 ms`).
- `POST /api/study/code` `mode="pytorch"` & `/api/study/code/package`: clean HTTP `400` refusal (`1.3–1.7 ms`).
- `POST /api/study/code` `mode="numpy"`: HTTP `200` (`276 ms`), generated **`1,843` lines (`82,384` bytes)**, **valid Python AST**, containing `class Gemma4`, `ffn_gate_inp.scale`, `layer_output_scale`, `softcap`, `Q6_K`, `Gemma4Tokenizer`, and `_decode`.
- *(Only `WARN` was querying nonexistent `blk.0.ffn_gate_exps.weight` instead of fused `blk.0.ffn_gate_up_exps.weight`, which returned HTTP `400` cleanly.)*

## Cluster Export, Sampling Controls & Reasoning Benchmark (Battery 09)
- **`scale_core.export_cluster_bundle` (`gemma4`):** Exported `['train_distributed.py', 'dsir_shard_config.json', 'requirements_gpu.txt', 'README_RUN.md']`; executing `train_distributed.py --dry-run --cpu` exited `0` (`Dry-run OK: exported dry.lora.gguf`).
- **`gguf_core` 3D MoE schema check:** `has_read_computed_entries = True`.
- **Seed reproducibility (`temp=0.8`):** `seed=12345` twice → **`'**Eventide Nomad**'`** == **`'**Eventide Nomad**'`**; `seed=99999` → **`'**Eventide Voyager**'`**.
- **Custom stop string (`stop=["5"]`):** `stop_type='word'`, `stopping_word='5'`, `content='1, 2, 3, 4, '`.
- **`min_p=0.05` + `repeat_penalty=1.2`:** Clean reply `'**Eventide Wanderer**'`.
- **SSE mid-stream client disconnect abort:** Aborted after `4` chunks; server immediately answered next request `'2 + 2 = 4'`.
- **6-problem reasoning benchmark (`enable_thinking=False`):** **`6 / 6` (100%)**:
  - `gsm1` (store apples): **`26`**
  - `gsm2` (train distance): **`150`**
  - `gsm3` (`3x+5=20`): **`5`**
  - `logic1` (Alice/Bob/Carol): **`Carol`**
  - `code1` (`len('hello')`): **`5`**
  - `fact1` (symbol `Au`): **`Gold`**
