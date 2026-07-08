"""
run_examples.py
----------------
Runs the TriageAgent over every ticket in examples/inputs.json, writes:
  - examples/outputs/<id>.json          (full trace, one file per ticket)
  - examples/outputs.json               (all results combined)
  - examples/SUMMARY.md                 (human-readable table)

Usage:
    python run_examples.py                 # local deterministic agent (default, offline)
    python run_examples.py --mode llm      # real Claude tool-calling (needs ANTHROPIC_API_KEY)
"""

import argparse
import json
import os
from schema import TriageInput
from agent import TriageAgent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="auto", choices=["auto", "local", "llm"])
    parser.add_argument("--inputs", default=os.path.join(os.path.dirname(__file__), "examples", "inputs.json"))
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), "examples"))
    args = parser.parse_args()

    with open(args.inputs) as f:
        raw_inputs = json.load(f)

    agent = TriageAgent(mode=args.mode)
    print(f"Active backend: {agent.active_backend}\n")

    out_dir = os.path.join(args.outdir, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    all_results = []
    summary_rows = []

    for raw in raw_inputs:
        ticket = TriageInput.from_dict(raw)
        result = agent.triage(ticket)
        result_dict = result.to_dict()
        all_results.append(result_dict)

        with open(os.path.join(out_dir, f"{ticket.id}.json"), "w") as f:
            json.dump(result_dict, f, indent=2)

        flag = " [ESCALATED]" if result.escalated_to_human else ""
        print(f"{ticket.id:6s} -> category={result.category:22s} priority={result.priority}  "
              f"conf={result.confidence:.2f}  next_tool={result.next_tool}{flag}")

        summary_rows.append({
            "id": ticket.id,
            "text": ticket.text[:70] + ("..." if len(ticket.text) > 70 else ""),
            "category": result.category,
            "priority": result.priority,
            "confidence": result.confidence,
            "next_tool": result.next_tool,
            "escalated": result.escalated_to_human,
        })

    with open(os.path.join(args.outdir, "outputs.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    md = ["# Triage Agent -- Example Run Summary\n",
          f"Backend used: `{agent.active_backend}`\n",
          "| id | ticket (truncated) | category | priority | confidence | next_tool | escalated |",
          "|---|---|---|---|---|---|---|"]
    for row in summary_rows:
        md.append(f"| {row['id']} | {row['text']} | {row['category']} | {row['priority']} | "
                   f"{row['confidence']:.2f} | {row['next_tool']} | {'yes' if row['escalated'] else 'no'} |")
    with open(os.path.join(args.outdir, "SUMMARY.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    print(f"\nWrote {len(all_results)} results to {out_dir}/, examples/outputs.json, examples/SUMMARY.md")


if __name__ == "__main__":
    main()
