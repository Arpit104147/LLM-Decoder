"""Offline unit tests for dataset_core.py (stdlib unittest, zero network access required)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dataset_core as dsc
import gguf_core as core


class TestDatasetCore(unittest.TestCase):
    def test_allocate_mixture_quotas_exact_hamilton(self):
        self.assertEqual(dsc.allocate_mixture_quotas([25, 25, 25, 12.5, 12.5], 400), [100, 100, 100, 50, 50])
        q = dsc.allocate_mixture_quotas([25, 25, 25, 12.5, 12.5], 101)
        self.assertEqual(sum(q), 101)
        self.assertGreaterEqual(q[0], q[3])
        q_small = dsc.allocate_mixture_quotas([90, 5, 5], 3)
        self.assertEqual(sum(q_small), 3)
        self.assertTrue(all(x >= 1 for x in q_small))
        with self.assertRaises(ValueError):
            dsc.allocate_mixture_quotas([0, 0], 10)

    def test_compute_row_indices_modes(self):
        s = dsc.compute_row_indices(10_000, "percent", 2.5, "strided", 42)
        self.assertEqual(len(s), 250)
        self.assertEqual(s, sorted(set(s)))
        self.assertEqual((s[0], s[-1]), (0, 9960))

        f = dsc.compute_row_indices(100, "count", 15, "first", 42)
        self.assertEqual(f, list(range(15)))

        r1 = dsc.compute_row_indices(500, "count", 25, "random", 7)
        r2 = dsc.compute_row_indices(500, "count", 25, "random", 7)
        self.assertEqual(r1, r2)
        self.assertEqual(len(r1), 25)
        self.assertEqual(r1, sorted(set(r1)))

        with self.assertRaises(ValueError):
            dsc.compute_row_indices(100, "percent", 120, "first", 0)

    def test_detect_column_mapping_all_major_schemas(self):
        m = dsc.detect_column_mapping(
            ["messages"],
            [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}],
        )
        self.assertEqual((m.kind, m.messages_col), ("chat", "messages"))

        m = dsc.detect_column_mapping(
            ["conversations"],
            [{"conversations": [{"from": "human", "value": "yo"}, {"from": "gpt", "value": "hey"}]}],
        )
        self.assertEqual((m.kind, m.messages_col), ("chat", "conversations"))

        m = dsc.detect_column_mapping(
            ["instruction", "input", "output"],
            [{"instruction": "Sum", "input": "1+2", "output": "3"}],
        )
        self.assertEqual((m.kind, m.question_col, m.answer_col, m.context_col), ("qa", "instruction", "output", "input"))

        m = dsc.detect_column_mapping(
            ["prompt", "chosen", "rejected"],
            [{"prompt": "Explain gravity", "chosen": "Mass attracts mass", "rejected": "Magic"}],
        )
        self.assertEqual((m.kind, m.question_col, m.answer_col), ("qa", "prompt", "chosen"))

        m = dsc.detect_column_mapping(["question", "answer"], [{"question": "2+2?", "answer": "2+2=4 #### 4"}])
        self.assertEqual((m.kind, m.question_col, m.answer_col), ("qa", "question", "answer"))

        m = dsc.detect_column_mapping(["problem", "solution"], [{"problem": "Solve x=1", "solution": "\\boxed{1}"}])
        self.assertEqual((m.kind, m.question_col, m.answer_col), ("qa", "problem", "solution"))

        m = dsc.detect_column_mapping(
            ["question", "choices", "answerKey"],
            [{"question": "Sky?", "choices": {"text": ["blue", "red"], "label": ["A", "B"]}, "answerKey": "A"}],
        )
        self.assertEqual((m.kind, m.choices_col, m.answer_col), ("qa", "choices", "answerKey"))

        m = dsc.detect_column_mapping(
            ["article", "highlights"],
            [{"article": "Long story...", "highlights": "Short summary."}],
        )
        self.assertEqual((m.kind, m.question_col, m.answer_col), ("qa", "article", "highlights"))

        m = dsc.detect_column_mapping(["text"], [{"text": "Some paragraph."}])
        self.assertEqual((m.kind, m.text_col), ("text", "text"))

    def test_qa_preserves_worked_solution_for_training(self):
        row = {
            "question": "What is 12 * 4 + 2?",
            "rationale": "First multiply 12 * 4 = 48. Then add 2 to get 50.",
            "answer": "50",
        }
        m = dsc.ColumnMapping(kind="qa", question_col="question", answer_col="answer")
        ex = dsc.row_to_canonical(row, 0, "cot", "Math", m)
        self.assertIsNotNone(ex)
        self.assertIn("12 * 4 = 48", ex.messages[-1]["content"])
        self.assertIn("50", ex.messages[-1]["content"])
        self.assertIsNotNone(ex.grade_item)
        self.assertEqual(ex.grade_item["value"], 50.0)

    def test_multimodal_chat_extracts_text_only(self):
        row = {
            "messages": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is 2+2?"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "4"}]},
            ]
        }
        ex = dsc.row_to_canonical(row, 0, "mm", "Multimodal", dsc.ColumnMapping(kind="chat", messages_col="messages"))
        self.assertIsNotNone(ex)
        self.assertEqual(ex.messages, [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}])

    def test_local_formats_pipe_csv_json_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "qa.txt").write_text("What is 2+2? | 4\nCapital of France? | Paris\n", encoding="utf-8")
            rows, cols = dsc.load_local_file(p / "qa.txt")
            self.assertEqual(len(rows), 2)
            self.assertIn("question", cols)

            (p / "ds.csv").write_text("question,answer\n1+1,2\n2+3,5\n", encoding="utf-8")
            rows_csv, cols_csv = dsc.load_local_file(p / "ds.csv")
            self.assertEqual((len(rows_csv), cols_csv), (2, ["question", "answer"]))

            (p / "ds.json").write_text(json.dumps({"data": [{"text": "hello world"}]}), encoding="utf-8")
            rows_json, cols_json = dsc.load_local_file(p / "ds.json")
            self.assertEqual((len(rows_json), cols_json), (1, ["text"]))

    def test_hf_inspect_and_cached_fetch_mocked(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            calls = []

            def fake_json(endpoint, params=None, hf_token=None, **kw):
                calls.append((endpoint, dict(params or {})))
                if endpoint == "/splits":
                    return {"splits": [{"config": "main", "split": "train"}, {"config": "main", "split": "test"}]}
                if endpoint == "/size":
                    return {"size": {"split": {"num_rows": 250, "num_bytes_parquet_files": 50_000}}}
                if endpoint == "/rows":
                    off = int(params["offset"])
                    ln = int(params["length"])
                    rows = [{"row_idx": off + i, "row": {"question": f"Q{off + i}?", "answer": f"#### {off + i}"}}
                            for i in range(ln) if off + i < 250]
                    return {"features": [{"name": "question"}, {"name": "answer"}], "rows": rows, "num_rows_total": 250}
                raise AssertionError(endpoint)

            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"), \
                 mock.patch.object(dsc, "hf_http_json", side_effect=fake_json):
                info = dsc.hf_inspect("https://huggingface.co/datasets/openai/gsm8k")
                self.assertEqual(info["repo_id"], "openai/gsm8k")
                self.assertEqual(info["selected_config"], "main")
                self.assertEqual(info["selected_split"], "train")
                self.assertEqual(info["total_rows"], 250)
                self.assertEqual(info["detected_mapping"]["kind"], "qa")

                wanted = [0, 5, 10, 180, 185, 220]
                rows1 = dsc.hf_fetch_rows("openai/gsm8k", "main", "train", wanted)
                self.assertEqual([i for i, _ in rows1], wanted)
                row_calls_first = [c for c in calls if c[0] == "/rows"]
                self.assertTrue(all(c[1]["length"] <= 100 for c in row_calls_first))

                n_before = len(calls)
                rows2 = dsc.hf_fetch_rows("openai/gsm8k", "main", "train", wanted)
                self.assertEqual([i for i, _ in rows2], wanted)
                self.assertEqual(len(calls), n_before)

    def test_hf_hub_raw_fallback_and_gated_error(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)

            def fake_gated(*a, **kw):
                raise ValueError("This Hugging Face dataset is gated or private. Enter a valid HF_TOKEN and accept the dataset terms.")

            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"), \
                 mock.patch.object(dsc, "hf_http_json", side_effect=fake_gated):
                with self.assertRaisesRegex(ValueError, "HF_TOKEN"):
                    dsc.hf_inspect("meta-llama/private-ds")

            def fake_fallback(endpoint, params=None, **kw):
                if endpoint == "/splits":
                    raise ValueError("datasets-server disabled")
                if endpoint.startswith(dsc.HF_HUB_API):
                    return {"siblings": [{"rfilename": "README.md"}, {"rfilename": "data/train.jsonl", "size": 200}]}
                raise AssertionError(endpoint)

            raw_jsonl = "\n".join(json.dumps({"question": f"P{i}", "answer": f"A{i}"}) for i in range(6)).encode("utf-8")
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"), \
                 mock.patch.object(dsc, "hf_http_json", side_effect=fake_fallback), \
                 mock.patch.object(dsc, "_http_get_bytes", return_value=raw_jsonl):
                info = dsc.hf_inspect("org/raw-only-ds")
                self.assertEqual(info["source_mode"], "hub_raw")
                self.assertEqual(info["total_rows"], 6)
                self.assertEqual(info["detected_mapping"]["kind"], "qa")

    def test_augment_knowledge_train_only_no_val_leak(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            p = tmp_path / "facts.jsonl"
            lines = [json.dumps({"question": f"What is secret code {i}?", "answer": f"Code-{i}"}) for i in range(20)]
            p.write_text("\n".join(lines), encoding="utf-8")
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                spec = dsc.DatasetMixtureSpec(
                    sources=[dsc.DatasetSourceSpec(
                        source_id="f0", category="Facts", origin="local", local_path=str(p),
                        take_mode="percent", take_value=100.0, mix_pct=100.0,
                    )],
                    total_samples=20, val_ratio=0.2, seed=42, natural_knowledge_mode=True,
                )
                mix = dsc.build_mixture(spec, log=lambda m: None)
                self.assertEqual(mix["total_val"], 4)
                # 16 train items expanded 3x (original + paraphrase + multi-turn)
                self.assertEqual(len(mix["train"]), 48)
                val_qs = {ex.question for ex in mix["val"]}
                for tr_ex in mix["train"]:
                    for vq in val_qs:
                        self.assertNotIn(vq, tr_ex.question)

    def test_build_mixture_five_categories_exact_ratios(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            specs = []
            ratios = [25.0, 25.0, 25.0, 12.5, 12.5]
            cats = ["Math", "Code", "Reasoning", "Chat", "Facts"]
            for i, (cat, pct) in enumerate(zip(cats, ratios)):
                p = tmp_path / f"{cat.lower()}.jsonl"
                if cat == "Chat":
                    lines = [json.dumps({"messages": [{"role": "user", "content": f"hi {j}"}, {"role": "assistant", "content": f"yo {j}"}]}) for j in range(40)]
                elif cat == "Facts":
                    lines = [json.dumps({"text": f"Fact number {j} is true."}) for j in range(40)]
                else:
                    lines = [json.dumps({"question": f"{cat} Q{j}?", "answer": str(j)}) for j in range(40)]
                p.write_text("\n".join(lines), encoding="utf-8")
                specs.append(dsc.DatasetSourceSpec(
                    source_id=f"ds_{i}",
                    category=cat,
                    origin="local",
                    local_path=str(p),
                    take_mode="percent",
                    take_value=100.0,
                    sampling="first",
                    mix_pct=pct,
                ))

            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                mix_spec = dsc.DatasetMixtureSpec(sources=specs, total_samples=160, val_ratio=0.2, seed=42)
                mix = dsc.build_mixture(mix_spec)
                self.assertEqual(mix["total_train"] + mix["total_val"], 160)
                by_cat = {r["category"]: r["train_n"] + r["val_n"] for r in mix["per_source"]}
                self.assertEqual(by_cat, {"Math": 40, "Code": 40, "Reasoning": 40, "Chat": 20, "Facts": 20})
                self.assertTrue(all(r["val_n"] > 0 for r in mix["per_source"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
