from __future__ import annotations
import math
import re
import time
import uuid
from collections import Counter
from typing import Any, Dict, List, Optional

KB_ARTICLES = [
    {
        "id": "KB-101",
        "title": "Checkout / API 500 errors - known outage patterns",
        "category": "technical_bug",
        "keywords": ["500", "error", "checkout", "api", "down", "outage", "production"],
        "resolution": "Escalate immediately to on-call SRE; check status page incident.",
        "severity": "critical",
    },
    {
        "id": "KB-102",
        "title": "Mobile app crash on large file upload",
        "category": "technical_bug",
        "keywords": ["crash", "upload", "photo", "image", "large file", "mobile", "app"],
        "resolution": "Known bug in v4.2, workaround: compress image below 5MB. Fix in v4.3.",
        "severity": "moderate",
    },
    {
        "id": "KB-103",
        "title": "Duplicate subscription charges",
        "category": "billing_payment",
        "keywords": ["charged twice", "duplicate", "double charge", "subscription", "refund"],
        "resolution": "Auto-refund duplicate charge via billing console, notify customer.",
        "severity": "high",
    },
    {
        "id": "KB-104",
        "title": "Card declined but funds still held / feature access blocked",
        "category": "billing_payment",
        "keywords": ["card declined", "still charged", "premium", "access blocked", "payment failed"],
        "resolution": "Release the hold, verify payment processor logs, restore access.",
        "severity": "high",
    },
    {
        "id": "KB-105",
        "title": "Suspicious login / account takeover indicators",
        "category": "account_security",
        "keywords": ["unauthorized", "login", "hacked", "password changed", "suspicious", "unknown location"],
        "resolution": "Force logout all sessions, require password reset + 2FA, notify security team.",
        "severity": "critical",
    },
    {
        "id": "KB-106",
        "title": "Enterprise data export anomaly / possible breach",
        "category": "account_security",
        "keywords": ["data export", "breach", "unauthorized export", "enterprise", "compromised"],
        "resolution": "Immediately page security incident response team, freeze API keys.",
        "severity": "critical",
    },
    {
        "id": "KB-107",
        "title": "CSV data export - how-to",
        "category": "general_inquiry",
        "keywords": ["export", "csv", "download data", "how do i"],
        "resolution": "Point customer to Settings > Export > CSV. Self-serve, no action needed.",
        "severity": "low",
    },
    {
        "id": "KB-108",
        "title": "Support hours / contact info",
        "category": "general_inquiry",
        "keywords": ["business hours", "contact", "support email", "hours"],
        "resolution": "Share standard support hours page link.",
        "severity": "low",
    },
]


PAST_TICKETS = [
    {"id": "T-2001", "text": "Our checkout API is throwing 500 errors for every customer right now, site is basically down",
     "category": "technical_bug", "priority": "P0", "resolution": "Paged SRE on-call, root cause was a bad deploy, rolled back in 12 min."},
    {"id": "T-2002", "text": "App keeps crashing whenever I attach a big photo to a listing",
     "category": "technical_bug", "priority": "P1", "resolution": "Confirmed known bug, gave workaround, filed for next release."},
    {"id": "T-2003", "text": "I got billed two times for the same monthly plan, please refund one of them",
     "category": "billing_payment", "priority": "P1", "resolution": "Refunded duplicate charge within 24h."},
    {"id": "T-2004", "text": "My payment failed but you still took the money and locked me out of premium",
     "category": "billing_payment", "priority": "P1", "resolution": "Released hold, restored premium access same day."},
    {"id": "T-2005", "text": "Someone logged into my account from a country I've never been to and changed my password",
     "category": "account_security", "priority": "P0", "resolution": "Forced logout, reset credentials, enabled 2FA."},
    {"id": "T-2006", "text": "We think there was unauthorized access to our company account and data may have been exported",
     "category": "account_security", "priority": "P0", "resolution": "Security incident opened, API keys rotated."},
    {"id": "T-2007", "text": "It would be nice if the mobile app supported a dark theme",
     "category": "feature_request", "priority": "P2", "resolution": "Logged in product backlog, no immediate action."},
    {"id": "T-2008", "text": "Could you add a way to bulk delete old records, would save a lot of time",
     "category": "feature_request", "priority": "P2", "resolution": "Logged as enhancement request."},
    {"id": "T-2009", "text": "Just wondering what your support hours are and how to reach you",
     "category": "general_inquiry", "priority": "P2", "resolution": "Shared support hours page, closed."},
    {"id": "T-2010", "text": "How can I export all of my account data to a spreadsheet",
     "category": "general_inquiry", "priority": "P2", "resolution": "Pointed to self-serve export feature."},
    {"id": "T-2011", "text": "This is the fourth time I've written in about the same billing issue and it's still broken, I'm done being patient",
     "category": "complaint_escalation", "priority": "P1", "resolution": "Escalated to senior billing specialist, resolved with account credit."},
    {"id": "T-2012", "text": "Extremely disappointed, this is unacceptable service and I want to speak to a manager",
     "category": "complaint_escalation", "priority": "P1", "resolution": "Escalated to team lead for direct outreach."},
]

_ESCALATION_LOG: List[Dict[str, Any]] = []  

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _tf(tokens: List[str]) -> Counter:
    return Counter(tokens)


def _cosine_tfidf(query_tokens: List[str], doc_tokens_list: List[List[str]]) -> List[float]:
    """Plain-stdlib TF-IDF cosine similarity between a query and each document."""
    all_docs = doc_tokens_list + [query_tokens]
    df = Counter()
    for doc in all_docs:
        for term in set(doc):
            df[term] += 1
    n_docs = len(all_docs)

    def vec(tokens):
        tf = _tf(tokens)
        v = {}
        for term, count in tf.items():
            idf = math.log((n_docs + 1) / (df[term] + 1)) + 1
            v[term] = count * idf
        return v

    qv = vec(query_tokens)
    q_norm = math.sqrt(sum(w * w for w in qv.values())) or 1e-9

    sims = []
    for doc in doc_tokens_list:
        dv = vec(doc)
        d_norm = math.sqrt(sum(w * w for w in dv.values())) or 1e-9
        dot = sum(w * dv.get(t, 0.0) for t, w in qv.items())
        sims.append(dot / (q_norm * d_norm))
    return sims



def kb_lookup(query: str, category: Optional[str] = None, top_k: int = 3) -> Dict[str, Any]:
    """
    Search the internal knowledge base for articles relevant to `query`,
    optionally filtered/boosted by `category`. Returns ranked matches with a
    0-1 relevance score, plus the known resolution/severity for the best match.
    """
    q_tokens = set(_tokenize(query))
    scored = []
    for art in KB_ARTICLES:
        kw_tokens = set()
        for kw in art["keywords"]:
            kw_tokens.update(_tokenize(kw))
        overlap = len(q_tokens & kw_tokens)
        if overlap == 0:
            continue
        score = overlap / max(len(kw_tokens), 1)
        if category and art["category"] == category:
            score += 0.25  # boost same-category articles
        scored.append((score, art))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:top_k]

    return {
        "query": query,
        "matches": [
            {
                "id": art["id"],
                "title": art["title"],
                "category": art["category"],
                "severity": art["severity"],
                "resolution": art["resolution"],
                "relevance": round(score, 3),
            }
            for score, art in top
        ],
        "best_severity": top[0][1]["severity"] if top else None,
    }




def similar_ticket_search(query: str, top_k: int = 3) -> Dict[str, Any]:
    """
    Search past resolved tickets for ones textually similar to `query` using
    TF-IDF cosine similarity (real vector search, not keyword matching).
    Returns their historical category/priority/resolution as precedent.
    """
    doc_tokens_list = [_tokenize(t["text"]) for t in PAST_TICKETS]
    q_tokens = _tokenize(query)
    sims = _cosine_tfidf(q_tokens, doc_tokens_list)

    ranked = sorted(zip(sims, PAST_TICKETS), key=lambda x: x[0], reverse=True)
    top = [(s, t) for s, t in ranked if s > 0][:top_k]

    return {
        "query": query,
        "matches": [
            {
                "id": t["id"],
                "text": t["text"],
                "category": t["category"],
                "priority": t["priority"],
                "resolution": t["resolution"],
                "similarity": round(s, 3),
            }
            for s, t in top
        ],
    }


# ---------------------------------------------------------------------------
# TOOL 3: draft_acknowledgment
# ---------------------------------------------------------------------------

_ACK_TEMPLATES = {
    "P0": (
        "Hi{name_clause}, thank you for flagging this. This has been marked "
        "CRITICAL (P0) and routed directly to our on-call team -- you should "
        "hear from a specialist within the hour. We're on it."
    ),
    "P1": (
        "Hi{name_clause}, thanks for reaching out. We've classified this as "
        "high priority (P1) and it's been assigned to a specialist who will "
        "follow up with you today."
    ),
    "P2": (
        "Hi{name_clause}, thanks for contacting us! We've logged your request "
        "({category_label}) and a member of our team will follow up within "
        "2-3 business days."
    ),
}

_CATEGORY_LABELS = {
    "technical_bug": "technical issue",
    "billing_payment": "billing question",
    "account_security": "account/security matter",
    "feature_request": "feature request",
    "general_inquiry": "general inquiry",
    "complaint_escalation": "escalation",
}


def draft_acknowledgment(category: str, priority: str, customer_name: Optional[str] = None,
                          summary: str = "") -> Dict[str, Any]:
    """
    Generate a canned first-response acknowledgment message appropriate to
    the given category/priority. A real system would send this via email/chat;
    here we just return the drafted text.
    """
    name_clause = f" {customer_name}" if customer_name else ""
    template = _ACK_TEMPLATES.get(priority, _ACK_TEMPLATES["P2"])
    message = template.format(name_clause=name_clause, category_label=_CATEGORY_LABELS.get(category, category))
    if summary:
        message += f"\n\nSummary on file: {summary}"
    return {"category": category, "priority": priority, "message": message}


# ---------------------------------------------------------------------------
# TOOL 4 (stretch): human_escalation
# ---------------------------------------------------------------------------

def human_escalation(reason: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Simulated human-in-the-loop hand-off. Used when the agent's confidence in
    its own category/priority decision is too low to act autonomously.
    Logs the escalation and returns a tracking id, standing in for e.g.
    opening a Slack alert / PagerDuty incident / manager queue item.
    """
    esc_id = f"ESC-{uuid.uuid4().hex[:8]}"
    record = {
        "escalation_id": esc_id,
        "reason": reason,
        "payload": payload,
        "created_at": time.time(),
        "status": "pending_human_review",
    }
    _ESCALATION_LOG.append(record)
    return record


def get_escalation_log() -> List[Dict[str, Any]]:
    """Utility for inspection/tests -- not one of the agent's callable tools."""
    return list(_ESCALATION_LOG)


# ---------------------------------------------------------------------------
# Tool registry: used by both the LLM agent (as function-calling schemas)
# and the local agent (as a plain name -> callable map).
# ---------------------------------------------------------------------------

TOOL_FUNCTIONS = {
    "kb_lookup": kb_lookup,
    "similar_ticket_search": similar_ticket_search,
    "draft_acknowledgment": draft_acknowledgment,
    "human_escalation": human_escalation,
}

# JSON-schema tool definitions in Anthropic's tool-use format, reused by
# llm_agent.py so the *same* python functions back both execution paths.
TOOL_SCHEMAS = [
    {
        "name": "kb_lookup",
        "description": "Search the internal knowledge base of known issues/articles for ones relevant to the ticket text. Returns ranked matches with severity and known resolutions.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search text, usually the ticket body or key phrases from it."},
                "category": {
                    "type": "string",
                    "enum": ["technical_bug", "billing_payment", "account_security",
                             "feature_request", "general_inquiry", "complaint_escalation"],
                    "description": "Optional category hint to boost matching articles.",
                },
                "top_k": {"type": "integer", "description": "Max number of results.", "default": 3},
            },
            "required": ["query"],
        },
    },
    {
        "name": "similar_ticket_search",
        "description": "Search past resolved support tickets for ones similar in meaning to the current ticket text, using TF-IDF similarity. Returns their historical category, priority, and how they were resolved -- useful precedent.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The current ticket text to find precedent for."},
                "top_k": {"type": "integer", "description": "Max number of results.", "default": 3},
            },
            "required": ["query"],
        },
    },
    {
        "name": "draft_acknowledgment",
        "description": "Draft a canned first-response acknowledgment message to send the customer, based on the decided category and priority.",
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string"},
                "priority": {"type": "string", "enum": ["P0", "P1", "P2"]},
                "customer_name": {"type": "string"},
                "summary": {"type": "string", "description": "One-line internal summary to attach to the ack."},
            },
            "required": ["category", "priority"],
        },
    },
    {
        "name": "human_escalation",
        "description": "Hand off this ticket to a human reviewer because the agent is not confident enough to decide the category/priority on its own. Use this ONLY when confidence is low or signals conflict.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "description": "Why the agent is unsure."},
                "payload": {"type": "object", "description": "Relevant context to hand to the human (ticket id, text, candidate categories, scores)."},
            },
            "required": ["reason", "payload"],
        },
    },
]
