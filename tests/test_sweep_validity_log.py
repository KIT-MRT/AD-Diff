"""Both sequential sweep scripts must record every silent partial completion in the sweep validity log.

Run: python tests/test_sweep_validity_log.py   (stdlib only: the scripts are parsed, not executed)

Why: `sweep_validity_warnings_log` (data_dir.json) is the only durable record of a sweep that FINISHED while covering
fewer pairs than its bench root implies: a config skipped past, a CLI-argument error on one item, insufficient images at
the requested concentration. None of those stop the sweep, none reach wandb, and each one silently changes any mean
computed over the sweep, so an empty validity log has to mean that the sweep is complete.

The invariant pinned here, which a future edit is likely to break: every `continue` past a run that produced no result
writes to the validity log first, in both scripts, and the line carries the sweep name.
"""
import ast
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRIVERS = ["sweeps/sweep_ad_datasets.py", "sweeps/sweep_pairedimagesets.py"]
DEFAULT_LOG = "sweep_validity_warnings.log"   # where a null key sends the log: the repository root

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def source(rel):
    with open(os.path.join(REPO, rel)) as f:
        return f.read()


# ---- 1. both drivers resolve the log path, and resolve it the same way -------------------------
# A script that never reads data_dir.json cannot log at all; one that reads it but skips
# expanduser writes to a literal "~/..." directory under the repo, which looks like success and
# is invisible to a reader who expands the path.
for rel in DRIVERS:
    src = source(rel)
    check(f"{rel} reads sweep_validity_warnings_log from data_dir.json",
          'json_data["sweep_validity_warnings_log"]' in src)
    check(f"{rel} falls back to {DEFAULT_LOG} at the repository root when the key is null "
          f"(never /dev/null: the warnings must not be discarded by default)",
          f'os.path.join(os.path.realpath(repo_root), "{DEFAULT_LOG}")' in src and '"/dev/null"' not in src)
    check(f"{rel} expands ~ (else it writes into a literal '~' dir the reader never checks)",
          "os.path.expanduser(sweep_validity_warnings_log)" in src)


# ---- 2. every `continue` past a failed run logs first ------------------------------------------
# The structural invariant, checked on the AST rather than by grep so that reordering or rewording
# the branch cannot pass. A `break` needs no log entry: it stops the sweep visibly. A `continue` is
# the dangerous one -- the sweep runs to the end and reports success.
def continues_without_log(tree):
    """Yield (lineno) for every `continue` whose own block has no validity-log write."""
    bad = []

    def block_logs(stmts):
        for st in stmts:
            for node in ast.walk(st):
                if isinstance(node, ast.With):
                    for item in node.items:
                        ctx = item.context_expr
                        if (isinstance(ctx, ast.Call)
                                and isinstance(ctx.func, ast.Name) and ctx.func.id == "open"
                                and ctx.args
                                and isinstance(ctx.args[0], ast.Name)
                                and ctx.args[0].id == "sweep_validity_warnings_log"):
                            return True
        return False

    def visit(node):
        for field, value in ast.iter_fields(node):
            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                if any(isinstance(s, ast.Continue) for s in value) and not block_logs(value):
                    bad.extend(s.lineno for s in value if isinstance(s, ast.Continue))
                for s in value:
                    visit(s)
            elif isinstance(value, ast.AST):
                visit(value)

    visit(tree)
    return bad


for rel in DRIVERS:
    tree = ast.parse(source(rel))
    bad = continues_without_log(tree)
    check(f"{rel}: every `continue` past a failed run writes to the validity log first "
          f"(offending lines: {bad})", not bad)

# The web script must actually write, so that deleting the write but leaving the path resolution
# cannot pass check 1 alone.
web = source("sweeps/sweep_pairedimagesets.py")
check("the web driver actually writes to the log (not merely resolves its path)",
      "with open(sweep_validity_warnings_log" in web)


# ---- 3. the log line is attributable to a sweep ------------------------------------------------
# A reader matches validity-log entries to a sweep by its name. A line without sweep_name is
# written but cannot be attributed -- worse than not logging, because the file's existence then
# argues the sweep was checked.
for rel in DRIVERS:
    tree = ast.parse(source(rel))
    writes = [n for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr == "write"]
    logged = [w for w in writes if isinstance(w.func.value, ast.Name)
              and w.func.value.id == "log_f"]
    check(f"{rel} has at least one validity-log write", logged)
    for w in logged:
        text = ast.unparse(w.args[0]) if w.args else ""
        check(f"{rel} line {w.lineno}: the logged line carries sweep_name so it can be "
              f"attributed", "sweep_name" in text)


# ---- 4. both scripts print the same flagged-skip message ----------------------------------------
check("the web script prints the shared 'Run for config <path> (index N) was skipped' form",
      'Run for config {cfg_file} (index {idx}) was ' in web
      and 'Run for index {idx} was skipped' not in web)


# ---- 5. the configured path is usable ----------------------------------------------------------
with open(os.path.join(REPO, "data_dir.json")) as f:
    configured = json.load(f).get("sweep_validity_warnings_log")
if configured:
    expanded = os.path.expanduser(configured)
    check("the configured validity-log path is absolute once expanded (a relative one would "
          "land in whichever working directory the sweep happened to use)", os.path.isabs(expanded))
    check("its parent directory exists, so the first append cannot fail",
          os.path.isdir(os.path.dirname(expanded)))
else:
    driver = source("sweeps/sweep_driver.py")
    check(f"data_dir.json leaves sweep_validity_warnings_log null; the sweep driver then writes {DEFAULT_LOG} at the "
          f"repository root too (one file for all sweeps)",
          f'os.path.join(REPO, "{DEFAULT_LOG}")' in driver and '"/dev/null"' not in driver)
    check(f"git ignores the default log ({DEFAULT_LOG} matches *.log)", "*.log" in source(".gitignore").split())
    check("docs/sweep_driver.md documents the key and its default",
          "sweep_validity_warnings_log" in source("docs/sweep_driver.md") and DEFAULT_LOG in source("docs/sweep_driver.md"))

print(f"\n{len(PASSED)} checks passed")
