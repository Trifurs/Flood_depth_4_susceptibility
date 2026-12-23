"""Check Python syntax, local imports, and project layout without executing experiments."""

import ast
import json
import symtable
import unicodedata
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
roots = [ROOT / k for k in ("experiments", "scripts", "tests", "tools")]


def source_file(path):
    """Skip Finder metadata and interpreter caches in local checkouts."""
    return (
        path.is_file()
        and "__pycache__" not in path.parts
        and path.name != ".DS_Store"
        and not path.name.startswith("._")
    )


def check_language(path, text):
    """Flag CJK scripts in source, docstrings, examples, and filenames."""
    if text.isascii():
        return
    for char in set(text):
        name = unicodedata.name(char, "")
        if name.startswith(("CJK", "IDEOGRAPHIC", "KANGXI", "BOPOMOFO", "FULLWIDTH")):
            errors.append(f"{path.relative_to(ROOT)}: unexpected character {name}")
            break


files = sorted(p for folder in roots for p in folder.rglob("*.py") if source_file(p))
errors = []
items = [p for p in ROOT.iterdir() if source_file(p)]
for folder in roots + [ROOT / "configs", ROOT / "docs"]:
    items.extend(p for p in folder.rglob("*") if source_file(p))
for item in items:
    check_language(item, item.relative_to(ROOT).as_posix())
    if item.suffix in {".py", ".cpp", ".md", ".txt", ".json"} or item.name == ".gitignore":
        check_language(item, item.read_text(encoding="utf-8"))
for p in files:
    text = p.read_text()
    compile(text, str(p), "exec")
    for n in ast.walk(ast.parse(text)):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            check_language(p, n.value)
        if isinstance(n, ast.ImportFrom) and n.module:
            target = p.parent / (n.module + ".py")
            if not target.is_file():
                continue
            st = symtable.symtable(target.read_text(), str(target), "exec")
            exposed = {k.get_name() for k in st.get_symbols() if k.is_assigned() or k.is_imported()}
            for name in n.names:
                if name.name not in exposed:
                    errors.append(f"{p.name}:{n.lineno} unknown {n.module}.{name.name}")
for p in (ROOT / "configs").glob("*.json"):
    if source_file(p):
        check_language(p, str(json.loads(p.read_text())))
for folder in roots:
    for path in folder.rglob("*"):
        if path == ROOT / "experiments/europe/retained.json":
            selected = json.loads(path.read_text(encoding="utf-8"))
            if len(selected) != 19 or len(set(selected)) != 19:
                errors.append("Invalid retained predictor list")
            continue
        if source_file(path) and path.suffix not in (".py", ".cpp"):
            errors.append(f"Unexpected item {path.relative_to(ROOT)}")
if errors:
    sys.exit("\n".join(errors))
print("Checked", len(files), "Python files and imports,", len(items), "source and documentation files.")
