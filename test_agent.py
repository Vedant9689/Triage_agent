"""
test_agent.py
-------------
Lightweight sanity checks (plain asserts, no pytest dependency needed --
but works fine under pytest too).

Run:  python3 test_agent.py
"""

from schema import TriageInput
from agent import TriageAgent
import tools


def test_tools_are_real_functions_with_real_output():
    kb = tools.kb_lookup("app crashes on photo upload", category="technical_bug")
    assert kb["matches"], "kb_lookup should find the known crash article"
    assert kb["matches"][0]["id"] == "KB-102"

    sim = tools.similar_ticket_search("someone hacked my account and changed my password")
    assert sim["matches"], "similar_ticket_search should find precedent"
    assert sim["matches"][0]["category"] == "account_security"

    ack = tools.draft_acknowledgment(category="billing_payment", priority="P1", customer_name="Sam")
    assert "Sam" in ack["message"]

    esc = tools.human_escalation("test reason", {"ticket_id": "x"})
    assert esc["status"] == "pending_human_review"
    print("OK: all four tools behave as real callables with real outputs")


def test_outage_is_p0_technical_bug():
    agent = TriageAgent(mode="local")
    out = agent.triage(TriageInput(id="t1", text="Production is completely down, 500 errors for all customers right now"))
    assert out.category == "technical_bug"
    assert out.priority == "P0"
    assert len(out.reasoning_trace) >= 4
    assert any(tc["tool"] == "kb_lookup" for tc in out.tool_calls)
    print("OK: outage ticket -> technical_bug / P0 with visible trace + real tool calls")


def test_low_signal_ticket_escalates():
    agent = TriageAgent(mode="local")
    out = agent.triage(TriageInput(id="t2", text="hey"))
    assert out.escalated_to_human is True
    assert out.next_tool == "human_escalation"
    assert any(tc["tool"] == "human_escalation" for tc in out.tool_calls)
    print("OK: ambiguous/low-signal ticket triggers human_escalation tool")


def test_security_breach_is_p0():
    agent = TriageAgent(mode="local")
    out = agent.triage(TriageInput(id="t3", text="Unauthorized access, someone hacked my account and changed my password"))
    assert out.category == "account_security"
    assert out.priority == "P0"
    print("OK: security breach -> account_security / P0")


def test_output_schema_has_required_fields():
    agent = TriageAgent(mode="local")
    out = agent.triage(TriageInput(id="t4", text="Would you consider adding a dark mode?"))
    d = out.to_dict()
    for field in ("category", "priority", "next_tool", "reasoning"):
        assert field in d and d[field], f"missing required field {field}"
    print("OK: output contains {category, priority, next_tool, reasoning}")


if __name__ == "__main__":
    test_tools_are_real_functions_with_real_output()
    test_outage_is_p0_technical_bug()
    test_low_signal_ticket_escalates()
    test_security_breach_is_p0()
    test_output_schema_has_required_fields()
    print("\nAll sanity tests passed.")
