# Triage Agent — Real Tool Calling

An agentic system that takes a free-text support ticket (plus optional metadata)
and produces a structured triage decision:

```json
{ "category": "...", "priority": "...", "next_tool": "...", "reasoning": "..." }
```

It reasons in visible, multi-step traces and makes **real function calls** to
three (+1 stretch) tools while deciding — it never just string-matches a
keyword to a label.

---

## 1. The problem framing

**Input:** a free-text support ticket + optional metadata (`customer_tier`, `customer_name`, ...).

**Categories** (6):
| category | meaning |
|---|---|
| `technical_bug` | something is broken, erroring, or crashing |
| `billing_payment` | charges, refunds, invoices, subscriptions |
| `account_security` | login issues, unauthorized access, breaches |
| `feature_request` | product suggestions, "please add X" |
| `general_inquiry` | questions, how-to, informational |
| `complaint_escalation` | repeated / unresolved / angry-customer complaints |

**Priority scheme** (3):
| priority | meaning | SLA |
|---|---|---|
| `P0` | Critical — outage, security breach, business-blocking payment failure | ~1 hour |
| `P1` | High — significant single-account impact, money at stake, escalated complaint | same business day |
| `P2` | Normal — informational, minor bug, feature request | 2–3 business days |

---

## 2. The tools (real callable functions, `tools.py`)

1. **`kb_lookup(query, category=None, top_k=3)`** — searches an internal knowledge
   base of known issues/articles, returns ranked matches with severity + resolution.
2. **`similar_ticket_search(query, top_k=3)`** — real TF-IDF cosine-similarity
   search (implemented from scratch, no shortcuts) over a corpus of past
   *resolved* tickets, returning their historical category/priority/resolution
   as precedent.
3. **`draft_acknowledgment(category, priority, customer_name=None, summary="")`** —
   drafts the customer-facing first-response message for the decided
   category/priority.
4. **`human_escalation(reason, payload)`** *(stretch goal, see §5)* — simulated
   hand-off to a human reviewer, used only when the agent's confidence is too low.

These are plain Python functions with typed, JSON-serializable I/O. They are
used identically by both execution backends below (`llm_agent.py` exposes
them to Claude as native tool-use schemas; `local_agent.py` calls them directly).

---

## 3. Two backends, one interface

### `local_agent.py` — deterministic, offline (default)
Runs with **zero dependencies and no API key**, so the whole project is
runnable and gradable immediately. It is **not** a string-matching shortcut:

1. **Signal extraction** — scores the ticket against ~6 weighted phrase
   lexicons per category (dozens of phrases, not one keyword) plus an
   urgency-phrase lexicon.
2. **Calls `kb_lookup`** (real tool call) for known-issue evidence.
3. **Calls `similar_ticket_search`** (real tool call, real TF-IDF vector
   search) for historical precedent.
4. **Synthesis** — combines lexicon scores + KB severity + precedent priority
   + metadata (e.g. `customer_tier: enterprise`) into a final category/priority,
   with every contributing factor logged.
5. **Confidence gate** — computes an overall confidence score; if it's below
   threshold, calls `human_escalation` instead of guessing (see §5).
6. **Calls `draft_acknowledgment`** (real tool call) to produce the next
   customer-facing artifact, unless escalated.

Every one of these steps is captured as a `ReasoningStep` with a
human-readable `thought` — that's the visible reasoning trace.

### `llm_agent.py` — real Claude tool-calling (optional, needs API key)
Drives Claude through Anthropic's native `tools=` function-calling loop using
the **exact same** tool implementations. Claude decides which tools to call,
in which order, executes them for real, and returns the final structured
JSON. This is included as a complete, working implementation of "real LLM
tool calling" — set `ANTHROPIC_API_KEY` and run with `--mode llm` to use it.

```bash
export ANTHROPIC_API_KEY=sk-...
pip install anthropic
python3 run_examples.py --mode llm
```

`agent.py`'s `TriageAgent(mode="auto")` picks `llm` if a key is present, else
falls back to `local` — same call site, same output schema either way.

---

## 4. Running it

```bash
cd triage_agent
python3 run_examples.py            # runs the 12 bundled examples, local backend
python3 test_agent.py              # sanity tests
```

Outputs:
- `examples/outputs/<id>.json` — full trace per ticket
- `examples/outputs.json` — all 12 combined
- `examples/SUMMARY.md` — human-readable table

To triage a single ad-hoc ticket:

```python
from schema import TriageInput
from agent import TriageAgent

agent = TriageAgent()  # mode="auto"
result = agent.triage(TriageInput(id="t1", text="My app crashes every time I upload a large photo"))
print(result.reasoning)
for step in result.reasoning_trace:
    print(step["step"], step["phase"], "-", step["thought"])
```

---

## 5. Stretch goal implemented: low-confidence human escalation

Per the instructions to pick **one** stretch goal, this project implements
the **low-confidence escalation path**. When the agent's overall confidence
score falls below `CONFIDENCE_ESCALATION_THRESHOLD = 0.35` (see
`local_agent.py`), it does not guess — it calls the real `human_escalation`
tool, which logs a pending review record with an escalation id and the
candidate category/priority for a human to confirm. `next_tool` is then
`"human_escalation"` and `escalated_to_human: true` in the output.

Example `ex10` (`"hey"`) in `/examples` demonstrates this: no lexicon signal,
no KB match, no similar-ticket match → confidence `0.00` → escalated.

---

## 6. Project layout

```
triage_agent/
├── schema.py           # TriageInput / TriageOutput / ReasoningStep dataclasses, categories & priorities
├── tools.py             # 4 real tool functions + mock KB / past-ticket data + Claude tool schemas
├── local_agent.py       # offline deterministic multi-signal reasoning agent (default backend)
├── llm_agent.py          # real Claude tool-use loop backend (optional, needs API key)
├── agent.py             # unified TriageAgent entry point (auto/local/llm)
├── run_examples.py      # batch-runs examples/inputs.json -> examples/outputs*
├── test_agent.py         # sanity tests
├── requirements.txt
├── README.md
└── examples/
    ├── inputs.json       # 12 test tickets
    ├── outputs.json      # combined results
    ├── SUMMARY.md         # human-readable table
    └── outputs/<id>.json  # per-ticket full trace
```

---

## 7. Why this satisfies "no silent magic"

Every `TriageOutput` includes:
- `reasoning` — the required one-paragraph "why" explanation.
- `reasoning_trace` — the full ordered list of steps the agent took, each
  with its own `thought`, and the exact tool input/output where a tool was
  called.
- `tool_calls` — a flat list of every real tool invocation (name, input,
  output, latency).

Nothing is decided silently: category, priority, and the escalate/proceed
decision are all traceable back to specific lexicon scores, tool results, or
metadata that are visible in the output JSON.
