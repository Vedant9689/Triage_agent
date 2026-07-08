"""
schema.py
---------
Typed data structures shared across the triage agent system.

Keeping these as plain dataclasses (rather than loose dicts) means every
part of the pipeline agrees on what a "ticket", a "tool call", and a
"decision" look like, and makes the JSON we write to /examples deterministic.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, Any, Dict, List
import time


# ---------------------------------------------------------------------------
# Fixed vocabulary the whole system commits to. This is intentionally small
# (4-6 categories, 3 priorities) per the assignment spec.
# ---------------------------------------------------------------------------

CATEGORIES = [
    "technical_bug",        # something is broken / erroring / crashing
    "billing_payment",      # money: charges, refunds, invoices, subscriptions
    "account_security",     # login, access, unauthorized activity, breaches
    "feature_request",      # "please add X" / product suggestions
    "general_inquiry",      # questions, how-to, informational
    "complaint_escalation", # repeat / unresolved / angry customer, service complaint
]

PRIORITIES = ["P0", "P1", "P2"]

PRIORITY_DEFINITIONS = {
    "P0": "Critical. Outage, security breach, data loss, or business-blocking "
          "payment failure. Requires human attention within ~1 hour.",
    "P1": "High. Significant impact on one customer/account, money at stake, "
          "or a repeated/escalated complaint. Same business day.",
    "P2": "Normal. Informational, minor bug, feature request, or general "
          "question. Standard queue, 2-3 business days.",
}

TOOLS = ["kb_lookup", "similar_ticket_search", "draft_acknowledgment", "human_escalation"]


@dataclass
class TriageInput:
    id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "TriageInput":
        return TriageInput(id=d.get("id", "unknown"), text=d["text"], metadata=d.get("metadata", {}))


@dataclass
class ToolCallRecord:
    """One real invocation of a tool function, with real input/output captured."""
    tool: str
    input: Dict[str, Any]
    output: Any
    latency_ms: float

    def to_dict(self):
        return asdict(self)


@dataclass
class ReasoningStep:
    """One step in the agent's visible chain of reasoning."""
    step: int
    phase: str          # e.g. "signal_extraction", "tool_call", "synthesis", "confidence_check"
    thought: str         # what the agent is thinking / deciding at this point
    tool_call: Optional[ToolCallRecord] = None

    def to_dict(self):
        d = {"step": self.step, "phase": self.phase, "thought": self.thought}
        if self.tool_call:
            d["tool_call"] = self.tool_call.to_dict()
        return d


@dataclass
class TriageOutput:
    id: str
    category: str
    priority: str
    next_tool: str
    reasoning: str                       # required "why" field, human-readable summary
    confidence: float
    reasoning_trace: List[Dict[str, Any]]  # full visible trace, every step
    tool_calls: List[Dict[str, Any]]       # flattened list of every tool call made
    acknowledgment_draft: Optional[str] = None
    escalated_to_human: bool = False
    agent_mode: str = "local"            # "local" (deterministic reasoner) or "llm" (Claude tool-use)
    generated_at: float = field(default_factory=time.time)

    def to_dict(self):
        return asdict(self)
