"""
local_agent.py
---------------
A deterministic, dependency-free reasoning agent that runs WITHOUT an API
key. It is the default execution path for this project so the whole thing
is runnable and testable offline.

Important: this is NOT "if 'urgent' in text: return P0". It is a small
multi-step pipeline that:

  1. Extracts weighted multi-category signal scores from the ticket text
     (many phrases per category, not a single keyword check).
  2. Calls the REAL kb_lookup tool and REAL similar_ticket_search tool to
     gather external evidence (precedent from a knowledge base and from
     past resolved tickets), and lets those results shift the decision.
  3. Synthesizes category + priority from the combination of (signal
     scores, KB severity, similar-ticket historical priority, urgency
     lexicon, metadata like customer_tier).
  4. Computes a confidence score. If confidence is too low, it calls the
     REAL human_escalation tool instead of guessing.
  5. Otherwise calls the REAL draft_acknowledgment tool to produce the
     next customer-facing artifact.

Every step is recorded as a ReasoningStep with a human-readable `thought`,
so the full trace is inspectable -- this is what "no silent magic" means
in practice. Swap this module for llm_agent.py to get the identical
interface backed by Claude's real tool-calling instead.
"""

from __future__ import annotations
import time
from typing import Any, Dict, List, Tuple

from schema import TriageInput, TriageOutput, ReasoningStep, ToolCallRecord
import tools


# ---------------------------------------------------------------------------
# Signal lexicons. Each category has many weighted phrases -- multi-word
# phrases are matched first (they're more specific), then single words.
# This produces a *score per category*, not a single winner-take-all match,
# which is what lets later steps (tool evidence, metadata) actually move
# the decision instead of it being locked in by string matching alone.
# ---------------------------------------------------------------------------

CATEGORY_SIGNALS: Dict[str, Dict[str, float]] = {
    "technical_bug": {
        "500 error": 3, "not working": 2, "doesn't work": 2, "isn't working": 2,
        "down": 2, "outage": 3, "crash": 3, "crashes": 3, "crashing": 3,
        "bug": 2, "glitch": 2, "broken": 2, "error": 1.5, "fails": 1.5,
        "failing": 1.5, "unresponsive": 2, "freeze": 2, "freezes": 2,
    },
    "billing_payment": {
        "charged twice": 3, "double charge": 3, "duplicate charge": 3,
        "refund": 2, "invoice": 2, "billing": 2, "subscription": 1.5,
        "card declined": 2.5, "still charged": 2, "overcharged": 2.5,
        "payment failed": 2.5, "charge": 1.5, "charged": 1.5, "price": 1,
    },
    "account_security": {
        "unauthorized": 3, "hacked": 3, "breach": 3.5, "compromised": 3,
        "password changed": 2.5, "unknown location": 2.5, "suspicious login": 3,
        "data export": 2.5, "locked out": 2, "2fa": 1.5, "security": 2,
        "login": 1, "access": 1,
    },
    "feature_request": {
        "feature request": 3, "would be great": 2, "please add": 2.5,
        "could you add": 2.5, "it would help if": 2, "suggestion": 1.5,
        "wish": 1.5, "enhancement": 2,
    },
    "general_inquiry": {
        "how do i": 2.5, "how can i": 2.5, "just want to know": 2,
        "wondering": 1.5, "question": 1.5, "business hours": 2.5,
        "contact": 1, "curious": 1.5, "is it possible": 1.5,
    },
    "complaint_escalation": {
        "third time": 3, "fourth time": 3, "again": 1, "still not fixed": 3,
        "unacceptable": 3, "frustrated": 2.5, "extremely disappointed": 3,
        "speak to a manager": 3, "worst": 2, "terrible": 2, "escalate": 2.5,
        "nobody has": 2, "done being patient": 3,
    },
}

# Phrases that push urgency/priority up regardless of category.
URGENCY_SIGNALS: Dict[str, float] = {
    "immediately": 2.5, "urgent": 2.5, "asap": 2, "critical": 2.5,
    "production": 2, "all customers": 2.5, "entire": 1.5, "right now": 1.5,
    "can't access": 1.5, "completely down": 2.5, "breach": 3, "unauthorized": 2,
}


def _score_categories(text_lower: str) -> Dict[str, float]:
    scores = {cat: 0.0 for cat in CATEGORY_SIGNALS}
    for cat, phrases in CATEGORY_SIGNALS.items():
        for phrase, weight in phrases.items():
            if phrase in text_lower:
                scores[cat] += weight
    return scores


def _urgency_score(text_lower: str) -> float:
    return sum(weight for phrase, weight in URGENCY_SIGNALS.items() if phrase in text_lower)


def _top_two(scores: Dict[str, float]) -> Tuple[Tuple[str, float], Tuple[str, float]]:
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    first = ordered[0]
    second = ordered[1] if len(ordered) > 1 else ("none", 0.0)
    return first, second


CONFIDENCE_ESCALATION_THRESHOLD = 0.35  # below this -> human_escalation


class LocalTriageAgent:
    """Deterministic, offline, fully-traced triage agent."""

    def triage(self, ticket: TriageInput) -> TriageOutput:
        trace: List[ReasoningStep] = []
        tool_calls: List[ToolCallRecord] = []
        step_no = 0
        text_lower = ticket.text.lower()

        # -- Step 1: signal extraction --------------------------------------
        step_no += 1
        cat_scores = _score_categories(text_lower)
        urgency = _urgency_score(text_lower)
        (top_cat, top_score), (second_cat, second_score) = _top_two(cat_scores)
        gap = top_score - second_score
        raw_confidence = 0.0 if top_score == 0 else min(1.0, (gap + top_score) / 6.0)

        trace.append(ReasoningStep(
            step=step_no, phase="signal_extraction",
            thought=(
                f"Scored ticket text against {len(CATEGORY_SIGNALS)} category lexicons. "
                f"Raw scores: {', '.join(f'{k}={v:.1f}' for k, v in sorted(cat_scores.items(), key=lambda kv: -kv[1]))}. "
                f"Urgency-phrase score: {urgency:.1f}. "
                f"Leading candidate: '{top_cat}' (score {top_score:.1f}) vs runner-up "
                f"'{second_cat}' (score {second_score:.1f}), gap={gap:.1f} -> "
                f"preliminary confidence {raw_confidence:.2f}."
            ),
        ))

        # -- Step 2: consult knowledge base (REAL tool call) -----------------
        step_no += 1
        t0 = time.time()
        kb_result = tools.kb_lookup(query=ticket.text, category=top_cat if top_score > 0 else None, top_k=3)
        kb_latency = (time.time() - t0) * 1000
        tc1 = ToolCallRecord(tool="kb_lookup",
                              input={"query": ticket.text, "category": top_cat if top_score > 0 else None, "top_k": 3},
                              output=kb_result, latency_ms=round(kb_latency, 3))
        tool_calls.append(tc1)
        best_kb = kb_result["matches"][0] if kb_result["matches"] else None
        trace.append(ReasoningStep(
            step=step_no, phase="tool_call",
            thought=(
                f"Calling kb_lookup to check for known matching issues. "
                + (f"Best match: {best_kb['id']} '{best_kb['title']}' "
                   f"(category={best_kb['category']}, severity={best_kb['severity']}, "
                   f"relevance={best_kb['relevance']})." if best_kb else
                   "No relevant KB articles found.")
            ),
            tool_call=tc1,
        ))

        # -- Step 3: consult past similar tickets (REAL tool call) -----------
        step_no += 1
        t0 = time.time()
        sim_result = tools.similar_ticket_search(query=ticket.text, top_k=3)
        sim_latency = (time.time() - t0) * 1000
        tc2 = ToolCallRecord(tool="similar_ticket_search",
                              input={"query": ticket.text, "top_k": 3},
                              output=sim_result, latency_ms=round(sim_latency, 3))
        tool_calls.append(tc2)
        best_sim = sim_result["matches"][0] if sim_result["matches"] else None
        trace.append(ReasoningStep(
            step=step_no, phase="tool_call",
            thought=(
                f"Calling similar_ticket_search for historical precedent. "
                + (f"Closest past ticket {best_sim['id']} (similarity={best_sim['similarity']}) "
                   f"was resolved as category={best_sim['category']}, priority={best_sim['priority']}."
                   if best_sim else "No sufficiently similar past tickets found.")
            ),
            tool_call=tc2,
        ))

        # -- Step 4: synthesis -------------------------------------------------
        step_no += 1
        final_category = top_cat if top_score > 0 else "general_inquiry"
        category_reasons = [f"lexicon signal score {top_score:.1f}" if top_score > 0 else "no strong lexicon signal (default)"]

        # Let tool evidence pull the category if lexicon signal was weak/tied.
        if best_kb and best_kb["relevance"] >= 0.3 and (top_score == 0 or gap < 1.0):
            final_category = best_kb["category"]
            category_reasons.append(f"KB match {best_kb['id']} (relevance {best_kb['relevance']}) supports category '{final_category}'")
        if best_sim and best_sim["similarity"] >= 0.5 and (top_score == 0 or gap < 1.0):
            final_category = best_sim["category"]
            category_reasons.append(f"similar past ticket {best_sim['id']} (similarity {best_sim['similarity']}) supports category '{final_category}'")

        # Priority synthesis: combine urgency lexicon, KB severity, past priority, metadata.
        priority_points = 0.0
        priority_reasons = []

        if urgency >= 4:
            priority_points += 3
            priority_reasons.append(f"high urgency-language score ({urgency:.1f})")
        elif urgency >= 2:
            priority_points += 1.5
            priority_reasons.append(f"moderate urgency-language score ({urgency:.1f})")

        # Only let KB severity / precedent influence priority when they actually
        # back the category we landed on -- otherwise an unrelated high-relevance
        # KB hit (e.g. a technical_bug article surfacing on generic keyword
        # overlap) could wrongly inflate priority for a billing/complaint ticket.
        if best_kb and best_kb["category"] == final_category:
            sev = best_kb["severity"]
            if sev == "critical":
                priority_points += 3
                priority_reasons.append(f"KB severity 'critical' ({best_kb['id']})")
            elif sev == "high":
                priority_points += 1.5
                priority_reasons.append(f"KB severity 'high' ({best_kb['id']})")

        if best_sim and best_sim["category"] == final_category:
            if best_sim["priority"] == "P0":
                priority_points += 2.5
                priority_reasons.append(f"most similar past ticket was P0 ({best_sim['id']})")
            elif best_sim["priority"] == "P1":
                priority_points += 1.2
                priority_reasons.append(f"most similar past ticket was P1 ({best_sim['id']})")


        if final_category == "complaint_escalation":
            priority_points += 1.2
            priority_reasons.append("category is complaint_escalation, floor-boosted")

        tier = (ticket.metadata or {}).get("customer_tier", "").lower()
        if tier in ("enterprise", "vip"):
            priority_points += 1.0
            priority_reasons.append(f"customer_tier metadata = '{tier}'")

        if priority_points >= 4.5:
            final_priority = "P0"
        elif priority_points >= 1.8:
            final_priority = "P1"
        else:
            final_priority = "P2"
            if not priority_reasons:
                priority_reasons.append("no urgency/severity/precedent signals found -> default normal queue")

        # Overall confidence blends category clarity with whether tools corroborated it.
        corroboration = 0.0
        if best_kb and best_kb["category"] == final_category:
            corroboration += 0.15
        if best_sim and best_sim["category"] == final_category:
            corroboration += 0.15
        overall_confidence = min(1.0, raw_confidence + corroboration)
        if top_score == 0 and not best_kb and not best_sim:
            overall_confidence = min(overall_confidence, 0.2)

        trace.append(ReasoningStep(
            step=step_no, phase="synthesis",
            thought=(
                f"Final category '{final_category}' chosen because: {'; '.join(category_reasons)}. "
                f"Priority points={priority_points:.1f} from: {'; '.join(priority_reasons) if priority_reasons else 'none'} "
                f"-> priority '{final_priority}'. Overall confidence={overall_confidence:.2f} "
                f"(lexicon clarity {raw_confidence:.2f} + tool corroboration {corroboration:.2f})."
            ),
        ))

        # -- Step 5: confidence gate -> escalate to human or proceed ---------
        step_no += 1
        escalated = False
        next_tool = "draft_acknowledgment"
        if overall_confidence < CONFIDENCE_ESCALATION_THRESHOLD:
            t0 = time.time()
            esc_result = tools.human_escalation(
                reason=(f"Low confidence ({overall_confidence:.2f} < {CONFIDENCE_ESCALATION_THRESHOLD}) "
                        f"in auto-classifying this ticket; signals were weak or conflicting."),
                payload={
                    "ticket_id": ticket.id, "text": ticket.text,
                    "candidate_category": final_category, "candidate_priority": final_priority,
                    "category_scores": cat_scores,
                },
            )
            esc_latency = (time.time() - t0) * 1000
            tc3 = ToolCallRecord(tool="human_escalation",
                                  input={"reason": "low_confidence", "ticket_id": ticket.id},
                                  output=esc_result, latency_ms=round(esc_latency, 3))
            tool_calls.append(tc3)
            escalated = True
            next_tool = "human_escalation"
            trace.append(ReasoningStep(
                step=step_no, phase="confidence_check",
                thought=(
                    f"Confidence {overall_confidence:.2f} is below the escalation threshold "
                    f"({CONFIDENCE_ESCALATION_THRESHOLD}). Rather than guess, calling human_escalation. "
                    f"Escalation id: {esc_result['escalation_id']}."
                ),
                tool_call=tc3,
            ))
        else:
            trace.append(ReasoningStep(
                step=step_no, phase="confidence_check",
                thought=(
                    f"Confidence {overall_confidence:.2f} meets the threshold "
                    f"({CONFIDENCE_ESCALATION_THRESHOLD}); proceeding autonomously without human review."
                ),
            ))

        # -- Step 6: draft acknowledgment (REAL tool call), unless escalated -
        ack_text = None
        step_no += 1
        if not escalated:
            t0 = time.time()
            ack_result = tools.draft_acknowledgment(
                category=final_category, priority=final_priority,
                customer_name=(ticket.metadata or {}).get("customer_name"),
                summary=ticket.text[:120],
            )
            ack_latency = (time.time() - t0) * 1000
            tc4 = ToolCallRecord(tool="draft_acknowledgment",
                                  input={"category": final_category, "priority": final_priority},
                                  output=ack_result, latency_ms=round(ack_latency, 3))
            tool_calls.append(tc4)
            ack_text = ack_result["message"]
            trace.append(ReasoningStep(
                step=step_no, phase="tool_call",
                thought="Calling draft_acknowledgment to prepare the customer-facing first response.",
                tool_call=tc4,
            ))
        else:
            trace.append(ReasoningStep(
                step=step_no, phase="skip",
                thought="Skipping draft_acknowledgment since this ticket was routed to a human for review first.",
            ))

        # -- Assemble final structured output --------------------------------
        why = (
            f"Classified as '{final_category}' / '{final_priority}' with confidence {overall_confidence:.2f}. "
            f"Category driven by: {'; '.join(category_reasons)}. "
            f"Priority driven by: {'; '.join(priority_reasons) if priority_reasons else 'default (no elevated signals)'}. "
            + ("Escalated to a human reviewer because confidence was below threshold."
               if escalated else
               f"Recommended next action: {next_tool}.")
        )

        return TriageOutput(
            id=ticket.id,
            category=final_category,
            priority=final_priority,
            next_tool=next_tool,
            reasoning=why,
            confidence=round(overall_confidence, 3),
            reasoning_trace=[s.to_dict() for s in trace],
            tool_calls=[tc.to_dict() for tc in tool_calls],
            acknowledgment_draft=ack_text,
            escalated_to_human=escalated,
            agent_mode="local",
        )
