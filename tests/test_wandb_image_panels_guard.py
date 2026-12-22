"""main.py must log the `group 1/2 images (...)` panels for EVERY arm, guarded by args["wandb"] alone.

Why: a block inserted before the panel loop can leave the loop nested under an unrelated condition, and then every arm
that does not meet it silently stops logging panels -- logging only, no metric affected, so nothing else catches it.
This test reads main.py's AST: the loop over `images` must be a direct child of an `if` whose test is args["wandb"].

Run: python tests/test_wandb_image_panels_guard.py   (stdlib only)
"""
import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
tree = ast.parse(src)

failures = []
checks = 0


def check(name, cond):
    global checks
    checks += 1
    if not cond:
        failures.append(name)
        print("FAIL:", name)


propose = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "propose"), None)
check("main.py defines propose()", propose is not None)

# parent links, so the enclosing chain of the panel loop can be read off
parents = {}
for node in ast.walk(propose):
    for child in ast.iter_child_nodes(node):
        parents[child] = node

loops = [n for n in ast.walk(propose) if isinstance(n, ast.For) and ast.unparse(n.iter).startswith("range(len(images))")]
check("exactly one panel loop over `images` in propose()", len(loops) == 1)
loop = loops[0]
body_src = ast.unparse(loop)
check("the loop logs the two panel keys", "group 1 images (" in body_src and "group 2 images (" in body_src and "wandb.log" in body_src)

chain = []
n = loop
while n in parents:
    n = parents[n]
    if isinstance(n, ast.If):
        chain.append(ast.unparse(n.test))
check(f"the loop's innermost guard is args['wandb'] (got {chain[:1]})", bool(chain) and chain[0] == "args['wandb']")
check("the loop is a DIRECT child of that guard, not nested deeper", isinstance(parents[loop], ast.If) and ast.unparse(parents[loop].test) == "args['wandb']")

print(f"{checks - len(failures)}/{checks} checks passed" if not failures else f"{len(failures)} of {checks} checks FAILED")
sys.exit(1 if failures else 0)
