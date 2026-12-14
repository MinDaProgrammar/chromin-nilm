"""Git clean filter: removes cell outputs from notebooks before they are stored in git.

Your local notebooks keep their outputs. Only the copy saved in the repository
is stripped, so plots and tables with Chromin data never end up in git.
"""
import json
import sys

raw = sys.stdin.read()
try:
    nb = json.loads(raw)
except ValueError:
    sys.stdout.write(raw)
    sys.exit(0)

for cell in nb.get("cells", []):
    if cell.get("cell_type") == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    cell.get("metadata", {}).pop("execution", None)

sys.stdout.write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
