"""Extract compact API documentation from an installed library image.

Runs with the image's Python and stdlib only. No imports of target libraries;
module specs locate source files, then AST extracts signatures and docstrings.
This avoids importing packages with side effects and keeps the retrieval corpus
small enough to index. Source-file paths are recorded as provenance.
"""
from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

LIBS = json.loads(Path("/work/libs.json").read_text())
OUT = Path("/work/docs")
OUT.mkdir(parents=True, exist_ok=True)
MAX_BYTES_PER_LIB = 8_000_000
MAX_FILES_PER_LIB = 4000


def module_root(name: str):
    try:
        spec = importlib.util.find_spec(name)
    except Exception:
        return None
    if spec is None:
        return None
    origin = spec.origin
    if origin in (None, "built-in", "frozen"):
        return None
    if spec.submodule_search_locations:
        return Path(list(spec.submodule_search_locations)[0])
    path = Path(origin)
    return path if path.suffix == ".py" else None


def api_text(path: Path, root: Path) -> str:
    try:
        raw = path.read_text(errors="ignore")
        tree = ast.parse(raw)
    except Exception:
        return ""
    chunks = []
    mod = ast.get_docstring(tree)
    rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    if mod:
        chunks.append(f"# {rel}\n{mod}")
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node)
            if not doc:
                continue
            if isinstance(node, ast.ClassDef):
                chunks.append(f"class {node.name}:\n{doc}")
            else:
                chunks.append(f"def {node.name}:\n{doc}")
    return "\n\n".join(chunks)


missing, manifest = [], []
for lib in LIBS:
    root = module_root(lib)
    if root is None:
        missing.append(lib)
        continue
    if root.is_file():
        candidates = [root]
        base = root.parent
    else:
        base = root
        files = [p for p in root.rglob("*.py")
                 if "test" not in p.parts and "tests" not in p.parts
                 and "__pycache__" not in p.parts]
        docs = [p for p in root.rglob("*")
                if p.suffix.lower() in (".rst", ".md", ".txt")
                and "test" not in p.parts and "tests" not in p.parts]
        candidates = sorted(docs) + sorted(files)
    parts, used = [], 0
    for path in candidates[:MAX_FILES_PER_LIB]:
        text = api_text(path, base)
        if not text:
            continue
        encoded = text.encode("utf-8", "ignore")
        if used + len(encoded) > MAX_BYTES_PER_LIB:
            break
        parts.append(text)
        used += len(encoded)
    if not parts:
        missing.append(lib)
        continue
    doc_id = len(manifest)
    text = f"Library: {lib}\n\n" + "\n\n".join(parts)
    (OUT / f"{doc_id:04d}.txt").write_text(text)
    manifest.append({"docid": doc_id, "lib": lib, "bytes": len(text),
                     "source_files": len(parts)})
Path("/work/docs_manifest.json").write_text(json.dumps(manifest, indent=1))
Path("/work/docs_missing.json").write_text(json.dumps(missing, indent=1))
print({"docs": len(manifest), "missing": missing})
