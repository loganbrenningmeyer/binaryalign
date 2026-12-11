"""Keep experiment scripts usable on machines with an ASCII locale."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class EncodingTests(unittest.TestCase):
    def test_explicit_text_encoding(self):
        for folder in ("src", "scripts"):
            for path in (ROOT / folder).rglob("*.py"):
                tree = ast.parse(path.read_bytes(), filename=str(path))
                for call in ast.walk(tree):
                    if not isinstance(call, ast.Call):
                        continue
                    name = getattr(call.func, "attr", None)
                    if isinstance(call.func, ast.Name):
                        name = call.func.id
                    if name not in {"read_text", "write_text", "open"}:
                        continue
                    options = {kw.arg: kw.value for kw in call.keywords}
                    if name == "open":
                        index = int(isinstance(call.func, ast.Name))
                        mode = options.get("mode")
                        if len(call.args) > index:
                            mode = call.args[index]
                        if isinstance(mode, ast.Constant) and "b" in mode.value:
                            continue
                    self.assertIn(
                        "encoding",
                        options,
                        f"{path}:{call.lineno} needs an explicit text encoding",
                    )

    def test_python_launchers_enable_utf8(self):
        for path in (ROOT / "scripts").rglob("*.sh"):
            source = path.read_text(encoding="utf-8")
            if "python" in source.lower():
                self.assertIn("PYTHONUTF8=1", source, path)
                self.assertIn("PYTHONIOENCODING=utf-8", source, path)
