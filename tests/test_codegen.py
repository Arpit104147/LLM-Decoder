"""
The code generator: GGUF -> standalone model.py, run by itself and compared with llama.cpp on tiny random models.

    python tests/test_codegen.py             a mix of families
    python tests/test_codegen.py all         every family of test_trace_arch.py
    python tests/test_codegen.py llama rwkv7  chosen ones
"""
import ast
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import test_trace_arch as ta          # noqa: E402
import codegen as cg                  # noqa: E402

DEFAULT = ("llama", "llama3-ropefreqs", "qwen3moe", "deepseek3", "gpt-oss", "gemma3", "mamba2", "jamba", "nemotron_h",
           "lfm3", "rwkv7", "gemma3n", "falcon-h1")
# 4-bit MXFP4: llama.cpp rounds the numbers flowing through these matrices, the generated program doesn't
ROUNDED = {"gpt-oss-mxfp4": 80.0}
ok = fail = 0


def check(cond, msg):
    global ok, fail
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    ok, fail = ok + bool(cond), fail + (not cond)


def build(name):
    spec = ta.FAMILIES[name]
    path = ta.TMP / f"{name}.gguf"
    ta.writer_for(spec)(spec, path)
    return path


def main():
    want = sys.argv[1:]
    names = list(ta.FAMILIES) if want == ["all"] else want or list(DEFAULT)
    for name in names:
        try:
            path = build(name)
            code = cg.generate(path)
            imported = {a.name.split(".")[0] for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Import) for a in n.names}
            imported |= {n.module.split(".")[0] for n in ast.walk(ast.parse(code)) if isinstance(n, ast.ImportFrom)}
            own = imported & {p.stem for p in cg.ROOT.glob("*.py")}
            r = cg.score(path, code, prompts=["the tattoo sat", "one seed, one tree"], n_new=6)
            good = r["agreement"] >= ROUNDED[name] if name in ROUNDED else r["passed"]
            check(good and not own, f"{name:20s} agrees with llama.cpp on {r['agreement']}% of {r['positions']} predictions "
                                    f"(avg probability difference {r['difference']:.1e}), {len(code.splitlines())} lines"
                  + (f"  IMPORTS THE APP: {own}" if own else ""))
        except Exception as e:
            check(False, f"{name}: {type(e).__name__}: {str(e)[-600:]}")

    # the file works on its own from the command line
    path = build("llama")
    (ta.TMP / "model.py").write_text(cg.generate(path), encoding="utf-8")
    p = subprocess.run([sys.executable, "-I", "-B", "model.py", str(path), "the", "-n", "4"], cwd=ta.TMP,
                       capture_output=True, text=True, timeout=120)
    check(p.returncode == 0 and len(p.stdout) > 1, "model.py runs from the command line" + ("" if not p.returncode else p.stderr[-400:]))
    head = (ta.TMP / "model.py").read_text(encoding="utf-8")
    check("blk.0.attn_q.weight" in head and "softmax" in head, "the header names the tensors and formulas")

    spec = ta.Spec("llama")
    spec.arch = "made-up-arch"
    ta.write_model(spec, ta.TMP / "unknown.gguf")
    try:
        cg.generate(ta.TMP / "unknown.gguf")
        check(False, "an unknown architecture is refused")
    except ValueError as e:
        check("made-up-arch" in str(e), "an unknown architecture is refused with the reason")
    print(f"\n{ok} passed, {fail} failed")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
