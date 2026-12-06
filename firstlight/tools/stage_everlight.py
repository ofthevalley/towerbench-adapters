"""Stage FirstLight's `yes-delay` V4 runtime (Everlight's code) for 16.635 as the package `native_runner_ev`.

    python -I tools/stage_everlight.py --source <FirstLight_CR yes-delay checkout> --fl <FL-Royale> --out <bundle dir>

The same steps FL-Royale's `research/v16635/tools/stage16_server.py` takes for General (main branch), with
three differences:

* the source is the `yes-delay` branch (Everlight's tensorizer, decoder and model);
* the backend stays real PyTorch (Everlight runs in torch, not ONNX);
* the package is renamed `native_runner_ev`, so it can share a process with General's `native_runner`.

Each staged module gets FL-Royale's cache16/forms16 in-memory rewrites applied to its text (16.635 pins,
hero forms, ability vocabulary 32, archetype capacity 480, address map), and `competitive_data` is bound to the
16.635 package (`competitive_v2`), exactly as for General. FirstLight's files are never edited.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

PKG = "native_runner_ev"


def load_rewrites(tools: Path) -> dict:
    """cache16.py's REWRITES / address map, without its import hook or its imports of FirstLight."""
    src = (tools / "cache16.py").read_text(encoding="utf-8")
    prefix = src.split("class _RewriteLoader", 1)[0]
    sys.path.insert(0, str(tools))
    g = {"__file__": str(tools / "cache16.py"), "__name__": "cache16_prefix"}
    exec(compile(prefix, str(tools / "cache16.py"), "exec"), g)
    return g


def rename(text: str) -> str:
    text = re.sub(r"\bfrom native_runner\b", f"from {PKG}", text)
    text = re.sub(r"\bimport native_runner\b", f"import {PKG}", text)
    text = re.sub(r"([\"'])native_runner\.", rf"\1{PKG}.", text)
    # forms16 (runtime part: extend_evidence) is staged inside the package
    text = text.replace('__import__("forms16")', f'__import__("{PKG}._forms16", fromlist=["_"])')
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--fl", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    tools = a.fl / "research/v16635/tools"
    g = load_rewrites(tools)
    REWRITES, ADDRESS_MODULES, rewrite_addresses, COMP16 = g["REWRITES"], g["ADDRESS_MODULES"], g["_rewrite_addresses"], tools.parent / "server16635" / g["COMP_NAME"]
    target = a.out / PKG
    if target.exists():
        shutil.rmtree(target)
    pending = ["native_runner.contracts", "native_runner.training.v4.tensorizer", "native_runner.training.v4.decoding",
               "native_runner.training.v4.factory", "native_runner.training.v4.model",
               "native_runner.training.v4.checkpoint", "native_runner.training.v4.native_actions",
               "native_runner.training.tracking"]
    seen, manifest, applied = set(), [], {}
    while pending:
        module = pending.pop()
        if module in seen:
            continue
        seen.add(module)
        relative = Path(*module.split(".")).with_suffix(".py")
        source = a.source / relative
        if not source.is_file():
            pkg_init = a.source / Path(*module.split(".")) / "__init__.py"
            if pkg_init.is_file():
                source, relative = pkg_init, Path(*module.split(".")) / "__init__.py"
            else:
                continue
        text = source.read_text(encoding="utf-8")
        if module in ADDRESS_MODULES:
            text = rewrite_addresses(module, text)
        for old, new in REWRITES.get(module, ()):
            if old not in text:
                raise RuntimeError(f"rewrite anchor missing in {module}: {old[:70]!r}")
            text = text.replace(old, new)
            applied[module] = applied.get(module, 0) + 1
        if module == "native_runner.competitive_data":
            text += (
                "\n\n# staged for 16.635 (as FL-Royale's stage16_server.py does for General)\n"
                "_FL16_ROOT = PACKAGE_ROOT / 'data' / 'competitive16635'\n"
                "GENERATED_DATA_ROOT = _FL16_ROOT\n"
                "_fl16_stock_manifest = _manifest\n\n\n"
                "def _manifest():\n"
                "    base = json.loads(json.dumps(_fl16_stock_manifest(), default=lambda o: dict(o) if hasattr(o, 'items') else list(o)))\n"
                "    m16 = json.loads((_FL16_ROOT / 'manifest16635.json').read_text(encoding='utf-8'))\n"
                "    for name, entry in m16['files'].items():\n"
                "        base['files'][name] = {**base['files'].get(name, {}), **entry}\n"
                "    return frozen_mapping(base)\n")
            applied[module] = applied.get(module, 0) + 1
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = module.split(".")
                if relative.name != "__init__.py":
                    base = base[:-1]
                base = base[:len(base) - (node.level - 1)] if node.level > 1 else base
                child = ".".join(base + (node.module.split(".") if node.module else []))
                if child == "native_runner" or child.startswith("native_runner."):
                    if child != "native_runner":
                        pending.append(child)
                    pending.extend(f"{child}.{n.name}" for n in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("native_runner."):
                pending.append(node.module)
            elif isinstance(node, ast.Import):
                pending.extend(n.name for n in node.names if n.name.startswith("native_runner."))
        staged = rename(text)
        dest = target / Path(*relative.parts[1:])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(staged, encoding="utf-8")
        for parent in dest.parents:
            if parent == target.parent:
                break
            if not (parent / "__init__.py").exists():
                (parent / "__init__.py").touch()
        manifest.append({"module": module, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                         "staged_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                         "rewrites": applied.get(module, 0), "address_rewrite": module in ADDRESS_MODULES})
    shutil.copytree(a.source / "native_runner/data/competitive", target / "data/competitive")
    shutil.copytree(COMP16, target / "data/competitive16635")
    shutil.copyfile(a.source / "native_runner/data/native_match.json", target / "data/native_match.json")
    forms = (tools / "forms16.py").read_text(encoding="utf-8")
    (target / "_forms16.py").write_text(rename(forms), encoding="utf-8")
    missing = sorted(set(REWRITES) - set(applied))
    (a.out / "source_manifest_everlight.json").write_text(json.dumps(
        {"schema": "towerbench-firstlight-everlight-semantics.v1", "package": PKG, "source": str(a.source),
         "modules": sorted(manifest, key=lambda m: m["module"]), "rewrites_not_staged": missing}, indent=1),
        encoding="utf-8")
    left = [str(f.relative_to(target)) for f in target.rglob("*.py")
            if re.search(r"\bnative_runner\b(?!_ev)", f.read_text(encoding="utf-8"))]
    print(json.dumps({"modules": len(manifest), "rewritten": applied, "rewrites_not_staged": missing,
                      "files_still_naming_native_runner": left}, indent=1))


if __name__ == "__main__":
    main()
