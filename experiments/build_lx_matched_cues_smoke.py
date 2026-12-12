"""Build the old-seed L1 wiring smoke. No fresh-seed execution."""
from pathlib import Path

MODULES = ("lx_trainable81_sweep","lx_residual_scale_shift","lx_matched_cues")


def build():
    root = Path(__file__).resolve().parent
    code = "import sys, types\n"
    for name in MODULES:
        source = (root / (name + ".py")).read_text(encoding="utf-8")
        code += f"m=types.ModuleType({name!r});sys.modules[{name!r}]=m\n"
        code += f"exec(compile({source!r},{name!r},'exec'),m.__dict__)\n"
    code += "print(m.historical_smoke())\n"
    if len(code.encode("utf-8")) > 16384:
        raise ValueError("L1 source budget exceeded")
    return code


if __name__ == "__main__":
    print(build(),end="")
