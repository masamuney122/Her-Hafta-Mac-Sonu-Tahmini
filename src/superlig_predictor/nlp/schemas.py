"""NLP/LLM yapılandırılmış sakatlık/ceza çıktı şeması."""

from typing import Literal

from pydantic import BaseModel, Field

StatusLiteral = Literal["injured", "suspended", "doubtful", "excluded", "available"]

# Olasılıksal sakatlık modellemesi için varsayılan oynama olasılıkları
STATUS_PLAY_PROBABILITY: dict[str, float] = {
    "available": 0.95,
    "doubtful": 0.50,
    "injured": 0.05,
    "suspended": 0.05,
    "excluded": 0.05,
}


class AvailabilityExtraction(BaseModel):
    player_name: str
    team_name: str
    status: StatusLiteral
    expected_return: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    source_url: str
    source_summary: str


class AvailabilityBatch(BaseModel):
    items: list[AvailabilityExtraction] = []
