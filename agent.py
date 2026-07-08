from __future__ import annotations
import os
from schema import TriageInput, TriageOutput
from local_agent import LocalTriageAgent


class TriageAgent:
    def __init__(self, mode: str = "auto"):
        self.mode = mode
        self._local = LocalTriageAgent()
        self._llm = None

        if mode == "llm":
            self._init_llm(required=True)
        elif mode == "auto":
            self._init_llm(required=False)
       

    def _init_llm(self, required: bool):
        try:
            from llm_agent import LLMTriageAgent
            self._llm = LLMTriageAgent()
        except Exception as e:
            if required:
                raise
            self._llm = None  

    @property
    def active_backend(self) -> str:
        return "llm" if self._llm is not None else "local"

    def triage(self, ticket: TriageInput) -> TriageOutput:
        if self._llm is not None:
            return self._llm.triage(ticket)
        return self._local.triage(ticket)
