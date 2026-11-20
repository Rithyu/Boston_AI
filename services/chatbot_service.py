"""Chatbot interface. Grounding is enforced by control flow (rule 5).

The pipeline is fixed. Phase 6 implements it as a template method, so no
subclass can reorder it:

  1. parse      text -> EventQuery          (deterministic; an LLM may only fill filter fields)
  2. retrieve   EventQuery -> EventRecords  (SQL through MemoryAgent; the only source of facts)
  3. if no records: return AnswerSource.NO_RECORDS. No model is called,
     so there is nothing that could invent an observation.
  4. compose    a model sees ONLY the retrieved records and must cite ids
  5. check      every cited id is in the retrieved set and at least one is
                cited; otherwise discard the prose and fall back to TEMPLATE
  6. respond    ChatResponse.evidence and retrieved_event_ids are copied
                from the database rows, never from model text. The
                ChatResponse validator rejects citations outside the retrieved set.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from models.messages import ChatQuery, ChatResponse


class ChatbotService(ABC):
    @abstractmethod
    async def answer(self, query: ChatQuery) -> ChatResponse: ...
