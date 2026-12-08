"""Canonical form of a c2f (coarse-to-fine) program.

A c2f program is fully determined by its COARSE string, its OPS string and the seed. canonical_program() parses those
out of the writer's text and emits the standard program around them; it returns None if COARSE or OPS can't be found.
"""
import re

_COARSE = re.compile(r'COARSE\s*=\s*"([^"]*)"')
_OPS = re.compile(r'OPS\s*=\s*"([^"]*)')                  # tolerate a missing closing quote
_SEED = re.compile(r"seed\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)")
_ITEM_EQ = re.compile(r"(A/\d+)\s*=\s*")                    # 'A/479 = 124 150' -> 'A/479 124 150'


def canonical_program(code: str):
    mc, mo = _COARSE.search(code), _OPS.search(code)
    if not mc or not mo:
        return None
    coarse = mc.group(1)
    ops = _ITEM_EQ.sub(r"\1 ", mo.group(1)).rstrip().rstrip(";")
    ms = _SEED.search(code)
    seed = f"{ms.group(1)}, {ms.group(2)}, {ms.group(3)}" if ms else "3.80, 3.80, 100"
    return ("import n2c_kit\n\n"
            "def predict_fold(sequence: str, msa=None):\n"
            f'    COARSE = "{coarse}"\n'
            f'    OPS = "{ops}"\n'
            f"    return n2c_kit.coarse_fine(COARSE, n2c_kit.seed({seed}).run_ops(OPS).coords(len(sequence)))\n")
