"""sense_results.txt -> 3k / 5k tables side by side (markdown)."""
import re, pathlib
L = pathlib.Path(__file__).parent
rows = {}
for line in (L / "sense_results.txt").read_text().splitlines():
    m = re.match(r"openvtla-(\w+)-dagger(?:_sel)?_(sense(?:_nodrop)?)-ftbest(@4999)? (\d+)/(\d+)", line)
    if m:
        task, var, k, s, n = m.groups()
        rows.setdefault((task, var), {})["5k" if k else "3k"] = (int(s), int(n))
f = lambda v: f"{v[0]}/{v[1]} ({100 * v[0] / v[1]:.0f}%)" if v and v[1] else "-"
out = ["| task | model | 3k | 5k |", "|---|---|---|---|"]
for (task, var), d in sorted(rows.items()):
    out.append(f"| {task} | `_{var}` | {f(d.get('3k'))} | {f(d.get('5k'))} |")
print("\n".join(out))
