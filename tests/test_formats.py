"""
The newer weight formats (Q1_0, Q2_0, NVFP4, IQ4_NL), which the gguf library alone can't all read or write.

For each, a tiny model keeps one matrix in that format, and llama.cpp runs the same file. llama.cpp looks a token up
by decoding the stored block exactly, so Q1_0, Q2_0 and IQ4_NL are used for the token embeddings. NVFP4 is a
multiply-only format with a ".scale" tensor beside it, so it is used for the output matrix. The same file is then
opened as a workspace, one number is edited, and it is exported again. A scale other than 1 must be applied as
llama.cpp applies it; a scale of an unknown shape must be refused.

  python test_formats.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import gguf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_trace_arch as ta                                        # also puts the project folder on the path
import gguf_core as core

ta.PORT = 8151
FORMATS = ("Q1_0", "Q2_0", "NVFP4", "IQ4_NL")
plain_model = ta.write_model


def write_model(spec, path, seed=0):
    """The usual tiny model, then the matrix spec.o['target'] re-encoded as spec.o['fmt']."""
    plain = Path(f"{path}.plain")
    n = plain_model(spec, plain, seed)
    r = core.open_gguf(plain)[0]
    w = gguf.GGUFWriter(str(path), spec.arch)
    for key, field in r.fields.items():
        if key not in core.PSEUDO_KEYS and key != "general.architecture":
            core._copy_kv(w, key, field)
    for t in r.tensors:
        if t.name == spec.o["target"]:
            x = core.full_tensor(t)
            data, raw, written, _note = core._encode(x, x.shape, spec.o["fmt"])
            assert written == spec.o["fmt"], written
            w.add_tensor(t.name, data, raw_dtype=raw)
            if spec.o["fmt"] == "NVFP4":
                w.add_tensor(t.name.replace(".weight", ".scale"), np.full(1, spec.o.get("scale", 1.0), np.float32))
        else:
            w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type if t.data.dtype == np.uint8 else None)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return n


ta.write_model = write_model


def main():
    quiet = lambda *_: None
    for fmt in FORMATS:
        name = f"llama-{fmt}"
        target = "output.weight" if fmt == "NVFP4" else "token_embd.weight"
        spec = ta.Spec("llama", D=128, hd=32, ff=128, fmt=fmt, target=target, tol=0.15 if fmt == "NVFP4" else None)     # llama.cpp rounds NVFP4 activations
        try:
            ta.compare_family(name, spec)
        except Exception as e:
            ta.check(False, f"{name}: {type(e).__name__}: {str(e)[:300]}")
            continue
        src = ta.TMP / f"{name}.gguf"
        ws = core.extract_workspace(src, max_rows=64, max_cols=64, overwrite=True, log=quiet)
        try:
            d = core.workspace_dir(ws)
            _, _, ot = core.open_source(d)
            t = ot[target]
            full = core.full_tensor(t)
            raw = core.raw_storage(t, 5, 9)
            ta.check(t.tensor_type.name == fmt and abs(float(raw["value"]) - float(full[5, 9])) < 1e-9,
                     f"{fmt}: the raw-storage view gives the same number as the grid")
            # a clearly different value: 1-bit weights can only change sign, the others get a new row maximum
            want = -float(full[5, 9]) if fmt == "Q1_0" else 3 * float(np.abs(full[5]).max())
            core.save_cells(ws, target, [(5, 9, want)])
            res = core.export_gguf(ws, log=quiet)
            out = {x.name: x for x in core.open_gguf(res["path"])[0].tensors}[target]
            new = core.full_tensor(out)
            changed = np.flatnonzero((out.data.reshape(full.shape[0], -1) != t.data.reshape(full.shape[0], -1)).any(1))
            near = np.sign(new[5, 9]) == np.sign(want) if fmt == "Q1_0" else abs(float(new[5, 9]) - want) < 0.25 * want
            ta.check(out.tensor_type.name == fmt and near
                     and set(changed) <= {5}, f"{fmt}: an edit keeps the format and rewrites only its own row")
        finally:
            shutil.rmtree(core.workspace_dir(ws), ignore_errors=True)
    ta.compare_family("NVFP4 with a scale", ta.Spec("llama", D=128, hd=32, ff=128, fmt="NVFP4",       # the rounding
                                                      target="output.weight", scale=2.0, tol=0.3))       # doubles too
    try:                                                      # 3 numbers fit neither the rows nor anything else
        ta.tc._check_weight_scales({"a.weight": np.zeros((4, 4), np.float32), "a.scale": np.ones(3, np.float32)})
        ta.check(False, "a weight scale of an unknown shape is refused")
    except ValueError as e:
        ta.check("scale" in str(e), "a weight scale of an unknown shape is refused instead of traced wrongly")
    print(f"\n{ta.ok} passed, {ta.fail} failed")
    sys.exit(1 if ta.fail else 0)


if __name__ == "__main__":
    main()
