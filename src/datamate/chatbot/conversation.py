"""Multi-turn conversation state manager for Chatbot Mode."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ConversationTurn:
    question: str
    as_of_date: str
    answer_text: str
    record: Optional[Dict[str, Any]] = None
    code: str = ""
    clarification: Optional[str] = None


@dataclass
class ConversationManager:
    """Maintains multi-turn dialogue history and pending clarification context."""

    max_history_turns: int = 6
    turns: List[ConversationTurn] = field(default_factory=list)
    pending_clarification: Optional[str] = None
    last_question_needing_clarification: Optional[str] = None

    def add_turn(self, turn: ConversationTurn) -> None:
        self.turns.append(turn)
        if turn.clarification:
            self.pending_clarification = turn.clarification
            self.last_question_needing_clarification = turn.question
        else:
            self.pending_clarification = None
            self.last_question_needing_clarification = None

    def clear(self) -> None:
        self.turns.clear()
        self.pending_clarification = None
        self.last_question_needing_clarification = None

    def resolve_question_with_clarification(self, user_input: str) -> str:
        """If the bot just asked a clarification question, combine original question + user's answer."""
        if self.pending_clarification and self.last_question_needing_clarification:
            return (
                f"{self.last_question_needing_clarification} "
                f"(Làm rõ theo câu hỏi '{self.pending_clarification}': {user_input})"
            )
        return user_input

    def build_history_summary(self, max_turns: Optional[int] = None) -> str:
        """Render a compact summary of recent turns to inject into the Tầng 1 prompt."""
        limit = self.max_history_turns if max_turns is None else max_turns
        recent = self.turns[-limit:] if limit > 0 else []
        if not recent:
            return ""
        lines: List[str] = []
        for idx, t in enumerate(recent, start=1):
            rec_str = json.dumps(t.record, ensure_ascii=False, default=str)[:220] if t.record else "null"
            lines.append(f"- Lượt {idx} ({t.as_of_date}): Hỏi: {t.question} | Kết quả: {rec_str}")
        return "\n".join(lines)
