#!/usr/bin/env python3
"""Compare the README, docs/ and AGENTS.md with the source files, as text and AST."""
import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def text(path):
    return (ROOT / path).read_text(encoding="utf-8")


README = text("README.md")
PAGES = {p: text(p) for p in ["README.md", "AGENTS.md", "docs/index.md", "docs/usage.md", "docs/models.md"]}
SOURCE = ast.parse(text("ovos_voice_embeddings/__init__.py"))
TESTS = text("tests/test_embedder.py")
PROJECT = tomllib.loads(text("pyproject.toml"))["project"]

errors = []


def check(label, got, expected):
    print(f"{label}: {got}")
    if got != expected:
        errors.append(f"{label}: pages give {got!r}, source gives {expected!r}")


# configuration keys and defaults
code_keys = {}
for node in ast.walk(SOURCE):
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "self.config.get":
        key, default = (ast.literal_eval(arg) for arg in node.args)
        code_keys[key] = default
rows = re.findall(r"^\| `(\w+)` \| `([^`]+)` \|", README, re.M)
check("config table", {k: ast.literal_eval(v) for k, v in rows}, code_keys)

# entry point, class and package names
entry_points = PROJECT["entry-points"]["opm.embeddings.voice"]
(name, target), = entry_points.items()
module, cls = target.split(":")
check("entry point", re.findall(r'load_voice_embeddings_plugin\("([^"]+)"\)', README), [name])
check("entry point group", "group `opm.embeddings.voice`" in README, True)
check("class import", re.findall(rf"from {module} import (\w+)", README), [cls])
check("class defined", cls in [n.name for n in SOURCE.body if isinstance(n, ast.ClassDef)], True)
check("install line", f"uv pip install --prerelease=allow {PROJECT['name']}" in README, True)

# default model and vector length
default_model = code_keys["model"]
check("default model in docs/models.md",
      re.findall(r"The default is `([^`]+)`", PAGES["docs/models.md"]), [default_model])
shape = re.search(r"emb\.shape == \((\d+),\)", TESTS).group(1)
check("vector shape in README output", re.findall(r"^\((\d+),\)$", README, re.M), [shape])
for page in ("docs/index.md", "docs/models.md"):
    check(f"vector length in {page}", re.findall(r"(\d+) numbers", PAGES[page]), [shape])

# the printed comparison of the example is a test assertion
margin = re.search(r"assert same > cross_1 \+ ([\d.]+)", TESTS).group(1)
check("example margin", re.findall(r"np\.dot\(a1, b1\) \+ ([\d.]+)", README), [margin])
output = re.search(r"^Output:\n\n```text\n(.*?)\n```", README, re.M | re.S).group(1).splitlines()
check("example output", output, [f"({shape},)", "True"])
check("class in the example", re.findall(r"^embedder = (\w+)\(\)", README, re.M), [cls])
for clip in re.findall(r"tests/fixtures/\w+\.wav", README):
    check(f"fixture {clip}", (ROOT / clip).is_file(), True)

# each Python block parses
for path, page in PAGES.items():
    blocks = re.findall(r"^```python\n(.*?)^```", page, re.M | re.S)
    for block in blocks:
        ast.parse(block)
    if blocks:
        print(f"{path}: {len(blocks)} python block(s) parse")

print("\n".join(errors) if errors else "docs agree with the source")
sys.exit(1 if errors else 0)
