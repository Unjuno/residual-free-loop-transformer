"""Build a compact L1 source file, preserving module boundaries and seed gates."""
import sys
from pathlib import Path

from lx_residual_fixed2 import FIXED2_SEEDS

MODULES = ("lx_trainable81_sweep", "lx_residual_scale_shift", "lx_residual_fixed2")


def build(seed, *, smoke=False):
    if type(seed) is not int or seed not in ((27239,) if smoke else FIXED2_SEEDS):
        raise ValueError("seed is not registered for this mode")
    root = Path(__file__).resolve().parent
    code = "import sys, types\n"
    for name in MODULES:
        source = (root / (name + ".py")).read_text(encoding="utf-8")
        code += f"m=types.ModuleType({name!r});sys.modules[{name!r}]=m\n"
        code += f"exec(compile({source!r},{name!r},'exec'),m.__dict__)\n"
    if smoke:
        code += ("out=m.json.dumps(m.make_report(27239,(27239,)),"
                 "allow_nan=False,separators=(',',':'))\n"
                 "if len(out.encode('utf-8'))+1>3500: raise ValueError('stdout budget exceeded')\n"
                 "print(out)\n")
    else:
        code += f"print(m.run({seed!r}))\n"
    if len(code.encode("utf-8")) > 16384:
        raise ValueError("L1 source budget exceeded")
    return code


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) not in (1, 2) or (len(args) == 2 and args[1] != "--smoke"):
        raise SystemExit("usage: python build_lx_residual_fixed2.py SEED [--smoke]")
    print(build(int(args[0]), smoke=len(args) == 2), end="")
