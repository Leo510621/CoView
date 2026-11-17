#!/usr/bin/env python3
"""Static, conservative function-level reachability over the CoView src/ tree.

usage: reach.py <src-dir> <tests-dir> <out.json> [--extra-test-root FILE ...]

Roots are fixed below (production / ops-CLI / tests). Conservative rules, all of
which can only keep code alive, never kill it:
  * lazy (function-local) imports count when the enclosing function is reached;
  * reaching any symbol or module executes that module's body (and parent packages);
  * decorators, defaults and bases of top-level defs run with the module body;
  * any attribute name used in reached code keeps every same-named method alive;
  * a class with a non-project base (verl/vLLM/torch...) keeps all its methods;
  * string constants naming a project module/symbol ("pkg.mod.Name") are references,
    and a module named that way also reaches its __main__ block (python -m);
  * getattr(x, "lit") counts as attribute "lit".
"""
import ast
import json
import re
import sys
from pathlib import Path

PKGS = ("api_pipeline", "collab_vlm", "coview_verl")
BENIGN_BASES = {"object", "Exception", "BaseException", "ValueError", "RuntimeError", "TypeError",
                "KeyError", "LookupError", "OSError", "AssertionError", "TypedDict", "NamedTuple",
                "Enum", "IntEnum", "str", "int", "float", "dict", "list", "tuple", "Protocol",
                "Generic", "ABC", "TimeoutError", "ConnectionError", "ArithmeticError"}
DOTTED = re.compile(r"^(?:%s)(?:\.[A-Za-z_]\w*)+$" % "|".join(PKGS))


def is_main_block(stmt):
    return (isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare)
            and isinstance(stmt.test.left, ast.Name) and stmt.test.left.id == "__name__")


class Module:
    def __init__(self, name, path, is_pkg):
        self.name, self.path, self.is_pkg = name, path, is_pkg
        self.tree = ast.parse(path.read_text(), str(path))
        self.lines = len(path.read_text().splitlines())
        self.defs = {}       # qual -> (ast node, kind, parent qual or None)
        self.body = []       # statements executed at import
        self.main = None
        self.imports = {}    # module-level alias -> target
        for stmt in self.tree.body:
            if is_main_block(stmt):
                self.main = stmt
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self._add_def(stmt, None)
                self.body.extend(stmt.decorator_list)
                if isinstance(stmt, ast.ClassDef):
                    self.body.extend(stmt.bases + [k.value for k in stmt.keywords])
                else:
                    self.body.extend(stmt.args.defaults + [d for d in stmt.args.kw_defaults if d])
            else:
                self.body.append(stmt)

    def _add_def(self, node, parent):
        qual = node.name if parent is None else f"{parent}.{node.name}"
        kind = "class" if isinstance(node, ast.ClassDef) else ("method" if parent else "function")
        self.defs[qual] = (node, kind, parent)
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    self._add_def(child, qual)

    def package(self, level):
        parts = self.name.split(".")
        if not self.is_pkg:
            parts = parts[:-1]
        return ".".join(parts[:len(parts) - (level - 1)] if level > 1 else parts)


class Graph:
    def __init__(self, src):
        self.mods = {}
        for path in sorted(src.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(src).with_suffix("")
            parts = list(rel.parts)
            is_pkg = parts[-1] == "__init__"
            if is_pkg:
                parts = parts[:-1]
            if parts and parts[0] in PKGS:
                self.mods[".".join(parts)] = Module(".".join(parts), path, is_pkg)
        for mod in self.mods.values():
            mod.imports = self.import_map(mod, mod.tree.body, top=True)
        self.reached = set()
        self.attrs = set()
        self.work = []

    # ---- import resolution -------------------------------------------------------------
    def import_map(self, mod, stmts, top=False):
        found = {}
        nodes = stmts if top else [n for s in stmts for n in ast.walk(s)]
        for node in nodes:
            if top and not isinstance(node, (ast.Import, ast.ImportFrom)):
                # module-level imports may sit inside try/if blocks, but not inside defs
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or is_main_block(node):
                    continue
                for sub in ast.walk(node):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        found.update(self._one_import(mod, sub))
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                found.update(self._one_import(mod, node))
        return found

    def _one_import(self, mod, node):
        found = {}
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    found[alias.asname] = ("mod", alias.name)
                else:
                    found[alias.name.split(".")[0]] = ("mod", alias.name.split(".")[0], alias.name)
            return found
        base = node.module or ""
        if node.level:
            pkg = mod.package(node.level)
            base = f"{pkg}.{base}" if base else pkg
        for alias in node.names:
            name = alias.asname or alias.name
            full = f"{base}.{alias.name}"
            found[name] = ("mod", full) if full in self.mods else ("sym", base, alias.name)
        return found

    # ---- reaching -------------------------------------------------------------------------
    def reach(self, key):
        if key in self.reached:
            return
        if key[0] in ("mod", "main") and key[1] not in self.mods:
            return
        if key[0] == "main" and self.mods[key[1]].main is None:
            return
        if key[0] == "def" and (key[1] not in self.mods or key[2] not in self.mods[key[1]].defs):
            return
        self.reached.add(key)
        self.work.append(key)

    def reach_module(self, name):
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            modname = ".".join(parts[:i])
            self.reach(("mod", modname))
            # PEP 562 hooks run implicitly on attribute access / dir() of the module
            for hook in ("__getattr__", "__dir__"):
                self.reach(("def", modname, hook))

    def resolve_symbol(self, modname, name, depth=0):
        """Reach `name` looked up in module `modname` (def, submodule or re-export)."""
        if depth > 8 or modname not in self.mods:
            return None
        self.reach_module(modname)
        mod = self.mods[modname]
        if name in mod.defs:
            self.reach(("def", modname, name))
            return ("def", modname, name)
        if f"{modname}.{name}" in self.mods:
            self.reach_module(f"{modname}.{name}")
            return ("mod", f"{modname}.{name}")
        target = mod.imports.get(name)
        if target:
            return self.reach_target(target, depth + 1)
        return None

    def reach_target(self, target, depth=0):
        if target[0] == "mod":
            self.reach_module(target[-1])
            return ("mod", target[1])
        return self.resolve_symbol(target[1], target[2], depth)

    def reach_dotted(self, text, as_main=False):
        parts = text.split(".")
        for i in range(len(parts), 0, -1):
            modname = ".".join(parts[:i])
            if modname in self.mods:
                self.reach_module(modname)
                if i == len(parts):
                    if as_main:
                        self.reach(("main", modname))
                    return
                rest = parts[i:]
                self.resolve_symbol(modname, rest[0])
                qual = rest[0]
                for attr in rest[1:]:
                    qual = f"{qual}.{attr}"
                    self.reach(("def", modname, qual))
                    self.attrs.add(attr)
                return

    def scan(self, modname, nodes, local_imports=None):
        mod = self.mods[modname]
        scope = dict(mod.imports)
        if local_imports:
            scope.update(local_imports)

        def lookup(name):
            if name in scope:
                return self.reach_target(scope[name])
            if name in mod.defs:
                self.reach(("def", modname, name))
                return ("def", modname, name)
            return None

        for top in nodes:
            for node in ast.walk(top):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for target in self._one_import(mod, node).values():
                        self.reach_target(target)
                        if target[0] == "mod" and len(target) == 3:
                            self.reach_module(target[2])
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    lookup(node.id)
                elif isinstance(node, ast.Attribute):
                    self.attrs.add(node.attr)
                    chain, base = [node.attr], node.value
                    while isinstance(base, ast.Attribute):
                        chain.append(base.attr)
                        base = base.value
                    if isinstance(base, ast.Name):
                        resolved = lookup(base.id)
                        for attr in reversed(chain):
                            if not resolved:
                                break
                            if resolved[0] == "mod":
                                resolved = self.resolve_symbol(resolved[1], attr)
                            elif resolved[0] == "def":
                                qual = f"{resolved[2]}.{attr}"
                                self.reach(("def", resolved[1], qual))
                                resolved = ("def", resolved[1], qual) if qual in self.mods[resolved[1]].defs else None
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if DOTTED.match(node.value):
                        self.reach_dotted(node.value, as_main=True)
                elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                      and node.func.id in ("getattr", "hasattr", "setattr") and len(node.args) >= 2
                      and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
                    self.attrs.add(node.args[1].value)

    def class_has_external_base(self, modname, qual, seen=None):
        seen = seen or set()
        if (modname, qual) in seen:
            return False
        seen.add((modname, qual))
        node = self.mods[modname].defs[qual][0]
        for base in node.bases:
            text = ast.unparse(base)
            head = text.split("[")[0].split(".")[-1]
            if head in BENIGN_BASES:
                continue
            target = self.mods[modname].imports.get(text.split(".")[0])
            if text in self.mods[modname].defs:
                if self.class_has_external_base(modname, text, seen):
                    return True
                continue
            if target and target[0] == "sym" and target[1] in self.mods:
                if target[2] in self.mods[target[1]].defs and self.class_has_external_base(target[1], target[2], seen):
                    return True
                continue
            return True
        return False

    def run(self):
        while True:
            while self.work:
                key = self.work.pop()
                mod = self.mods[key[1]]
                if key[0] == "mod":
                    self.scan(key[1], mod.body)
                elif key[0] == "main":
                    self.scan(key[1], [mod.main], self.import_map(mod, [mod.main]))
                else:
                    node, kind, parent = mod.defs[key[2]]
                    if parent:
                        self.reach(("def", key[1], parent))
                    if kind == "class":
                        self.scan(key[1], [s for s in node.body if not isinstance(
                            s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))] + node.decorator_list + node.bases)
                    else:
                        self.scan(key[1], [node], self.import_map(mod, [node]))
            grew = False
            for key in list(self.reached):
                if key[0] != "def":
                    continue
                mod = self.mods[key[1]]
                if mod.defs[key[2]][1] != "class":
                    continue
                external = self.class_has_external_base(key[1], key[2])
                for qual, (node, kind, parent) in mod.defs.items():
                    if parent != key[2] or ("def", key[1], qual) in self.reached:
                        continue
                    name = qual.rsplit(".", 1)[-1]
                    if external or (name.startswith("__") and name.endswith("__")) or name in self.attrs:
                        self.reach(("def", key[1], qual))
                        grew = True
            if not grew and not self.work:
                return


def roots_prod(g):
    for m in ("coview_verl.main", "coview_verl.resume"):
        g.reach_module(m)
        g.reach(("main", m))
    # config string actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls
    g.reach_dotted("api_pipeline.vllm_vision_worker.QwenVisionFlashWorker")
    # live supervisor (supfix-20261112/supervise.py complete_step) and its val_report.py
    g.reach_dotted("coview_verl.campaign.latest_complete_checkpoint")
    for s in ("coview_verl.data.read_canonical_manifest", "coview_verl.sentinel._choice",
              "coview_verl.sentinel._needs_collaboration", "coview_verl.sentinel.collaborator_sentinel"):
        g.reach_dotted(s)


def roots_cli(g):
    for name, mod in g.mods.items():
        if mod.main is not None:
            g.reach_module(name)
            g.reach(("main", name))
    for s in ("coview_verl.config.main", "coview_verl.launch.main", "coview_verl.main.main"):
        g.reach_dotted(s)


def roots_files(g, files):
    """Treat external files (tests, tools, ops scripts) as fully executed importers."""
    for path in files:
        tree = ast.parse(Path(path).read_text(), str(path))
        fake = Module.__new__(Module)
        fake.name, fake.path, fake.is_pkg, fake.tree = "__ext__", Path(path), False, tree
        fake.defs, fake.body, fake.main = {}, [tree], None
        g.mods["__ext__"] = fake
        fake.imports = g.import_map(fake, tree.body, top=True)
        g.scan("__ext__", [tree], g.import_map(fake, [tree]))
        del g.mods["__ext__"]
        g.run()


FRAMEWORK_ATTRS = set()


def framework_attrs(dirs):
    """Attribute names the frameworks use: they call our hooks/mixins by name."""
    for d in dirs:
        for path in Path(d).rglob("*.py"):
            try:
                tree = ast.parse(path.read_bytes())
            except (SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    FRAMEWORK_ATTRS.add(node.attr)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.isidentifier():
                    FRAMEWORK_ATTRS.add(node.value)


def solve(src, setup, extra=None):
    g = Graph(src)
    g.attrs |= FRAMEWORK_ATTRS
    setup(g)
    if extra:
        roots_files(g, extra)
    g.run()
    return g


def main():
    src, tests, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    args = sys.argv[4:]
    split = args.index("--frameworks") if "--frameworks" in args else len(args)
    ext_tools, frameworks = args[:split], args[split + 1:]
    framework_attrs(frameworks)
    print("framework attribute names", len(FRAMEWORK_ATTRS))
    test_files = sorted(str(p) for p in tests.glob("test_*.py"))
    prod = solve(src, roots_prod)
    cli = solve(src, lambda g: (roots_prod(g), roots_cli(g)), ext_tools)
    test = solve(src, lambda g: None, test_files)
    report = {"modules": {}, "defs": []}
    for name, mod in prod.mods.items():
        report["modules"][name] = {"path": str(mod.path), "lines": mod.lines,
                                   "prod": ("mod", name) in prod.reached,
                                   "cli": ("mod", name) in cli.reached,
                                   "test": ("mod", name) in test.reached}
        for qual, (node, kind, parent) in mod.defs.items():
            key = ("def", name, qual)
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            report["defs"].append({"module": name, "qual": qual, "kind": kind, "parent": parent,
                                   "line": start, "end": node.end_lineno, "lines": node.end_lineno - start + 1,
                                   "prod": key in prod.reached, "cli": key in cli.reached,
                                   "test": key in test.reached})
    out.write_text(json.dumps(report, indent=1))
    print("prod reached", len(prod.reached), "cli", len(cli.reached), "test", len(test.reached))


if __name__ == "__main__":
    main()
