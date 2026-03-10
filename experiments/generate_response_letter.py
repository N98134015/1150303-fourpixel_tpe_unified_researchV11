
"""
experiments/generate_response_letter.py

Generate a point-by-point Response Letter *skeleton* from:
- docs/response_mapping_52.json (comment -> evidence mapping)
- a grid output directory produced by run_comprehensive_experiment.py

What it does:
1) For each of the 52 comment entries, it lists:
   - Suggested evidence (tables/figures)
   - Expected output files (glob patterns)
   - The command to generate them
2) It checks whether those files exist under the provided --grid-dir
   and marks FOUND / MISSING.
3) It writes a Markdown file (Response_Letter.md) you can paste into the rebuttal.

Usage:
  python experiments/generate_response_letter.py --grid-dir out/grid_astronaut_robust
"""
from __future__ import annotations

import sys
from pathlib import Path
_THIS = Path(__file__).resolve()
_REPO = _THIS.parents[1]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import argparse
import json
import glob
from typing import List, Dict, Any


def _glob_any(base: Path, pattern: str) -> List[Path]:
    # pattern is relative to base
    p = str(base / pattern)
    return [Path(x) for x in glob.glob(p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-dir", required=True)
    ap.add_argument("--mapping", default=str(_REPO / "docs" / "response_mapping_52.json"))
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    grid_dir = Path(args.grid_dir)
    mapping_path = Path(args.mapping)

    if not mapping_path.exists():
        raise SystemExit(f"Mapping file not found: {mapping_path}")

    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))

    out_md = Path(args.out_md) if args.out_md else (grid_dir / "Response_Letter.md")

    lines: List[str] = []
    lines.append("# Response Letter (Auto-generated Skeleton)\n")
    lines.append(f"- Grid dir: `{grid_dir}`\n")
    lines.append(f"- Mapping: `{mapping_path}`\n")
    lines.append("\n---\n")

    for item in mapping:
        cid = item["id"]
        title = item.get("title", f"Comment {cid}")
        lines.append(f"## Comment {cid}: {title}\n")
        lines.append("> (Paste the original reviewer/editor comment text here.)\n\n")
        lines.append("### Response (template)\n")
        lines.append("- We have added the requested experiments/analysis and updated the manuscript accordingly.\n")
        lines.append("- Evidence is provided below (tables/figures), and the exact commands to regenerate are documented.\n\n")

        lines.append("### Evidence checklist\n")
        for ev in item.get("evidence", []):
            label = ev.get("label", "Evidence")
            outputs = ev.get("outputs", [])
            cmd = ev.get("command", "")
            # check existence
            found_all = True
            found_details = []
            for pat in outputs:
                hits = _glob_any(grid_dir, pat) if ("*" in pat or "?" in pat or "[" in pat) else ([grid_dir / pat] if (grid_dir / pat).exists() else [])
                if hits:
                    found_details.append(f"- ✅ `{pat}`  ({len(hits)} match)")
                else:
                    found_all = False
                    found_details.append(f"- ❌ `{pat}`  (missing)")
            status = "FOUND" if found_all else "MISSING"
            lines.append(f"- **{label}** — **{status}**\n")
            lines.extend([f"  {d}\n" for d in found_details])
            if cmd:
                lines.append(f"  - Reproduce: `{cmd}`\n")
        lines.append("\n---\n")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote: {out_md}")


if __name__ == "__main__":
    main()
