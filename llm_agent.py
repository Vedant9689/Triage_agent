"""
llm_agent.py
------------
The "real LLM tool calling" execution path: drives Claude through
Anthropic's native tool-use loop, using the *exact same* tool
implementations from tools.py (TOOL_FUNCTIONS / TOOL_SCHEMAS).

This requires the `anthropic` package and an ANTHROPIC_API_KEY environment
variable. It is not exercised in the bundled /examples (those are generated
by local_agent.py so the project runs fully offline), but this module is a
complete, working implementation -- swap AGENT_MODE=llm (see agent.py) to
use it against the live API.

The loop:
  1. Send the ticket + system prompt (instructions, category/priority
     definitions, and required output schema) with `tools=TOOL_SCHEMAS`.
  2. While Claude responds with tool_use blocks: execute the real python
     function, append a tool_result, and record everything (input, output,
     Claude's own stated reasoning text) into the visible trace.
  3. When Claude stops calling tools and returns final structured JSON,
     parse it into a TriageOutput.
"""

from __future__ import annotations
import json
import os
import time
from typing import Any, Dict, List

from schema import TriageInput, TriageOutput, ReasoningStep, ToolCallRecord, CATEGORIES, PRIORITIES
import tools

MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = f"""You are a support-ticket triage agent. Given a free-text ticket
(and optional metadata), you must decide:
  - category: exactly one of {CATEGORIES}
  - priority: exactly one of {PRIORITIES}
      P0 = critical (outage, security breach, business-blocking payment failure)
      P1 = high (significant single-account impact, money at stake, repeated complaint)
      P2 = normal (informational, minor bug, feature request)
  - next_tool: the tool you recommend as the next workflow action
      (e.g. "draft_acknowledgment" or "human_escalation")
  - reasoning: a clear "why" explanation a human reviewer could audit

You have real tools available: kb_lookup, similar_ticket_search,
draft_acknowledgment, human_escalation. Use kb_lookup and
similar_ticket_search to gather evidence BEFORE deciding. If, after using
the tools, you are still unsure (conflicting or weak evidence), call
human_escalation instead of guessing.

When you are done gathering evidence, respond with ONLY a JSON object
(no markdown fences, no prose) with exactly these keys:
{{"category": "...", "priority": "...", "next_tool": "...", "reasoning": "..."}}
"""


class LLMTriageAgent:
    """Drives Claude's real tool-use loop. Requires `anthropic` + API key."""

    def __init__(self, model: str = MODEL):
        try:
            import anthropic  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "The 'anthropic' package is required for LLMTriageAgent. "
                "Install with: pip install anthropic"
            ) from e
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")

        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def triage(self, ticket: TriageInput) -> TriageOutput:
        import anthropic  # local import so module import itself never requires the package

        user_content = f"Ticket id: {ticket.id}\nMetadata: {json.dumps(ticket.metadata)}\n\nTicket text:\n{ticket.text}"
        messages: List[Dict[str, Any]] = [{"role": "user", "content": user_content}]

        trace: List[ReasoningStep] = []
        tool_calls: List[ToolCallRecord] = []
        step_no = 0
        escalated = False
        ack_text = None

        for _ in range(6):  # hard cap on agent turns to avoid runaway loops
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                system=SYSTEM_PROMPT,
                tools=tools.TOOL_SCHEMAS,
                messages=messages,
            )

            # Record any reasoning text Claude produced this turn.
            text_parts = [b.text for b in response.content if b.type == "text"]
            if text_parts:
                step_no += 1
                trace.append(ReasoningStep(step=step_no, phase="llm_reasoning", thought=" ".join(text_parts)))

            tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

            if response.stop_reason != "tool_use" or not tool_use_blocks:
                # Final answer expected in the text content.
                final_text = " ".join(text_parts).strip()
                try:
                    parsed = json.loads(final_text)
                except json.JSONDecodeError:
                    # Be lenient: try to extract the first {...} block.
                    start, end = final_text.find("{"), final_text.rfind("}")
                    parsed = json.loads(final_text[start:end + 1])

                step_no += 1
                trace.append(ReasoningStep(step=step_no, phase="final_decision",
                                            thought=f"Claude returned final structured decision: {parsed}"))

                return TriageOutput(
                    id=ticket.id,
                    category=parsed["category"],
                    priority=parsed["priority"],
                    next_tool=parsed.get("next_tool", "draft_acknowledgment"),
                    reasoning=parsed["reasoning"],
                    confidence=1.0 if not escalated else 0.3,
                    reasoning_trace=[s.to_dict() for s in trace],
                    tool_calls=[tc.to_dict() for tc in tool_calls],
                    acknowledgment_draft=ack_text,
                    escalated_to_human=escalated,
                    agent_mode="llm",
                )

            # Execute every requested tool call for real, then continue the loop.
            messages.append({"role": "assistant", "content": response.content})
            tool_results = []
            for block in tool_use_blocks:
                step_no += 1
                fn = tools.TOOL_FUNCTIONS[block.name]
                t0 = time.time()
                try:
                    output = fn(**block.input)
                except Exception as e:  # surface tool errors back to the model
                    output = {"error": str(e)}
                latency = (time.time() - t0) * 1000

                if block.name == "human_escalation":
                    escalated = True
                if block.name == "draft_acknowledgment" and "message" in output:
                    ack_text = output["message"]

                tc = ToolCallRecord(tool=block.name, input=block.input, output=output, latency_ms=round(latency, 3))
                tool_calls.append(tc)
                trace.append(ReasoningStep(step=step_no, phase="tool_call",
                                            thought=f"Claude called {block.name}({block.input}).", tool_call=tc))

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(output),
                })
            messages.append({"role": "user", "content": tool_results})

        raise RuntimeError("LLMTriageAgent exceeded max turns without a final decision.")
