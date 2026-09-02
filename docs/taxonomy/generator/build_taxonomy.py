"""Build FAIRLIB_TAXONOMY.html from a scan of the fairlib source tree.

Reads errors.py, events.py, and the out-of-taxonomy error modules at a git
ref (default: the tag of the version in pyproject.toml), extracts every
class with the ast module (docstring, bases, fields, enum members, verbatim
source), and inlines the result as JSON into template.html together with
app.js. Only a tagged, published release is ever documented.

Usage (from the repository root, in its venv):
    python docs/taxonomy/generator/build_taxonomy.py               # tag of pyproject's version
    python docs/taxonomy/generator/build_taxonomy.py --ref v0.6.2
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
# Inside the repository the script lives at docs/taxonomy/generator/; the page it
# writes sits one level up and the repository root two levels above that.
_IN_REPO = len(HERE.parents) > 2 and (HERE.parents[2] / "pyproject.toml").exists()
DEFAULT_REPO = HERE.parents[2] if _IN_REPO else pathlib.Path.home() / "fair_llm"
DEFAULT_OUT = (
    HERE.parent / "FAIRLIB_TAXONOMY.html"
    if _IN_REPO
    else pathlib.Path.home() / "FAIRLIB_TAXONOMY.html"
)

ERROR_FILES = {
    # module path -> file path. The public taxonomy plus the one deliberate
    # built-in a consumer meets: the missing-optional-dependency guard. The
    # chaos harness is an internal instrument and stays out.
    "fairlib.core.errors": "fairlib/core/errors.py",
    "fairlib.core.optional_deps": "fairlib/core/optional_deps.py",
}
EVENT_FILE = "fairlib/core/events.py"
ERROR_BASE_NAMES = {"Exception", "ImportError"}
# Wiring-time errors a consumer never catches; they stay out of the page.
EXCLUDED_ERRORS = {"EventBusError"}


def git_show(repo: str, ref: str, path: str) -> str | None:
    proc = subprocess.run(
        ["git", "-C", repo, "show", f"{ref}:{path}"],
        capture_output=True,
        text=True,
    )
    return proc.stdout if proc.returncode == 0 else None


def git_sha(repo: str, ref: str) -> str:
    return subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "--short", ref], text=True
    ).strip()


def version_of(repo: str, ref: str) -> str:
    text = git_show(repo, ref, "pyproject.toml") or ""
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    return m.group(1) if m else "unknown"


def top_level_exports(repo: str, ref: str) -> set[str]:
    """The names listed in fairlib/__init__.py __all__ at ref."""
    src = git_show(repo, ref, "fairlib/__init__.py") or ""
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return {ast.literal_eval(e) for e in node.value.elts}
    return set()


def base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ast.unparse(node)


def enum_members(cls: ast.ClassDef, lines: list[str]) -> list[dict]:
    members = []
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, ast.Name) and target.id.isupper():
                value = (
                    ast.literal_eval(stmt.value)
                    if isinstance(stmt.value, ast.Constant)
                    else ast.unparse(stmt.value)
                )
                # A trailing "# comment" on the member line, or on the
                # closing line of a parenthesised member, is its gloss.
                comment = ""
                for ln in range(stmt.lineno, stmt.end_lineno + 1):
                    src = lines[ln - 1]
                    if "#" in src:
                        comment = src.split("#", 1)[1].strip()
                members.append({"name": target.id, "value": value, "comment": comment})
    return members


def dataclass_fields(cls: ast.ClassDef) -> list[dict]:
    fields = []
    for stmt in cls.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            default = ast.unparse(stmt.value) if stmt.value is not None else None
            fields.append(
                {
                    "name": stmt.target.id,
                    "type": ast.unparse(stmt.annotation),
                    "default": default,
                }
            )
    return fields


def init_signature(cls: ast.ClassDef) -> str | None:
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
            args = ast.unparse(stmt.args)
            return f"({args})"
    return None


def public_methods(cls: ast.ClassDef) -> list[dict]:
    out = []
    for stmt in cls.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name.startswith("_"):
                continue
            kind = "method"
            for dec in stmt.decorator_list:
                if base_name(dec) == "classmethod":
                    kind = "classmethod"
                elif base_name(dec) == "staticmethod":
                    kind = "staticmethod"
            doc = ast.get_docstring(stmt) or ""
            out.append(
                {
                    "name": stmt.name,
                    "kind": kind,
                    "signature": f"({ast.unparse(stmt.args)})",
                    "doc": doc.split("\n\n")[0].replace("\n", " "),
                }
            )
    return out


def docstring_attributes(doc: str) -> list[dict]:
    """Parse a Google-style Attributes: block into name/description pairs."""
    if not doc or "Attributes:" not in doc:
        return []
    block = doc.split("Attributes:", 1)[1]
    attrs: list[dict] = []
    for line in block.splitlines():
        if not line.strip():
            if attrs:
                break
            continue
        m = re.match(r"^\s{4}(\w+):\s*(.*)$", line)
        if m:
            attrs.append({"name": m.group(1), "doc": m.group(2).strip()})
        elif attrs and line.startswith(" " * 8):
            attrs[-1]["doc"] += " " + line.strip()
    return attrs


def extract_classes(source: str, module: str) -> list[dict]:
    tree = ast.parse(source)
    lines = source.splitlines()
    out = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        bases = [base_name(b) for b in node.bases]
        doc = ast.get_docstring(node) or ""
        nested_enums = []
        for stmt in node.body:
            if isinstance(stmt, ast.ClassDef) and any(
                base_name(b) == "Enum" for b in stmt.bases
            ):
                nested_enums.append(
                    {
                        "name": f"{node.name}.{stmt.name}",
                        "doc": ast.get_docstring(stmt) or "",
                        "members": enum_members(stmt, lines),
                    }
                )
        policy = {}
        for stmt in node.body:
            if (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == "_POLICY"
                and isinstance(stmt.value, ast.Dict)
            ):
                for k, v in zip(stmt.value.keys, stmt.value.values):
                    policy[base_name(k)] = ast.literal_eval(v)
        retryable_kinds = None
        for stmt in node.body:
            if (
                isinstance(stmt, ast.Assign)
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == "_RETRYABLE_KINDS"
            ):
                retryable_kinds = [
                    base_name(e)
                    for e in ast.walk(stmt.value)
                    if isinstance(e, ast.Attribute)
                ]
        out.append(
            {
                "name": node.name,
                "module": module,
                "bases": bases,
                "doc": doc,
                "summary": doc.split("\n\n")[0].replace("\n", " ").strip(),
                "attributes": docstring_attributes(doc),
                "init": init_signature(node),
                "methods": public_methods(node),
                "enums": nested_enums,
                "enum_members": enum_members(node, lines)
                if any(b == "Enum" for b in bases)
                else [],
                "policy": policy,
                "retryable_kinds": retryable_kinds,
                "fields": dataclass_fields(node),
                "is_dataclass": any(
                    base_name(d) == "dataclass"
                    or (isinstance(d, ast.Call) and base_name(d.func) == "dataclass")
                    for d in node.decorator_list
                ),
                "lineno": node.lineno,
                "end_lineno": node.end_lineno,
                "source": "\n".join(lines[node.lineno - 1 : node.end_lineno]),
            }
        )
    return out


def error_classes(repo: str, ref: str) -> list[dict]:
    """Every class at ref whose ancestry reaches FairlibError (plus the ImportError outlier)."""
    found: list[dict] = []
    for module, path in ERROR_FILES.items():
        src = git_show(repo, ref, path)
        if src is None:
            continue
        for cls in extract_classes(src, module):
            found.append(cls)
    by_name = {c["name"]: c for c in found}

    def is_error(c: dict, seen: set[str] | None = None) -> bool:
        seen = seen or set()
        for b in c["bases"]:
            if b in ERROR_BASE_NAMES:
                return True
            if b in by_name and b not in seen:
                seen.add(b)
                if is_error(by_name[b], seen):
                    return True
        return False

    return [c for c in found if is_error(c) and c["name"] not in EXCLUDED_ERRORS]


def event_classes(repo: str, ref: str) -> tuple[list[dict], list[dict]]:
    src = git_show(repo, ref, EVENT_FILE)
    if src is None:
        return [], []
    classes = extract_classes(src, "fairlib.core.events")
    events = [c for c in classes if "FairlibEvent" in c["bases"]]
    companions = [c for c in classes if "FairlibEvent" not in c["bases"]]
    return events, companions


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(DEFAULT_REPO))
    ap.add_argument(
        "--ref",
        default=None,
        help="git ref to document (default: v<pyproject version>)",
    )
    ap.add_argument("--template", default=str(HERE / "template.html"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument(
        "--json", default=None, help="also write the extracted data as JSON here"
    )
    args = ap.parse_args()

    if args.ref is None:
        head_version = version_of(args.repo, "HEAD")
        args.ref = f"v{head_version}"
    version = version_of(args.repo, args.ref)

    errors = error_classes(args.repo, args.ref)
    events, companions = event_classes(args.repo, args.ref)
    exported = top_level_exports(args.repo, args.ref)
    for c in errors + events + companions:
        c["top_level"] = c["name"] in exported
    data = {
        "version": version,
        "ref": args.ref,
        "commit": git_sha(args.repo, args.ref),
        "generated": dt.date.today().isoformat(),
        "errors": errors,
        "events": events,
        "companions": companions,
    }
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(data, indent=1))

    template = pathlib.Path(args.template).read_text()
    payload = json.dumps(data).replace("</", "<\\/")
    app_js = (HERE / "app.js").read_text()
    html = template.replace("/*__TAXONOMY_DATA__*/null", payload).replace(
        "/*__APP_JS__*/", app_js
    )
    pathlib.Path(args.out).write_text(html)
    print(
        f"wrote {args.out}: fairlib {version} @ {args.ref} ({data['commit']}), "
        f"{len(errors)} error classes, {len(events)} events"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
