from __future__ import annotations

from pydantic import BaseModel, Field

from ..models import ToolResult
from .registry import ToolContext, tool


class ChoiceOption(BaseModel):
    title: str = Field(description="Short action title, e.g. 'Compare sales by region'")
    description: str = Field(description="One sentence explaining why this is worth doing")
    prompt: str = Field(
        description="The full instruction to send as the user's next message when this option is clicked"
    )


class OfferChoicesParams(BaseModel):
    question: str = Field(description="Question shown above the options")
    options: list[ChoiceOption] = Field(min_length=2, max_length=4)


@tool(
    "offer_choices",
    category="meta",
    title_zh="下一步选项",
    title_en="Next steps",
    description=(
        "Offer 2-4 concrete next-step options at the end of a substantive analysis. "
        "The UI adds a 'write my own' option automatically. Each option's prompt is sent as the "
        "user's next message when clicked, so make it a complete instruction."
    ),
    params=OfferChoicesParams,
    cost="low",
)
def offer_choices(ctx: ToolContext, p: OfferChoicesParams) -> ToolResult:
    letters = "ABCD"
    items = [
        {
            "letter": letters[index],
            "title": option.title[:80],
            "description": option.description[:180],
            "prompt": option.prompt[:2000],
        }
        for index, option in enumerate(p.options)
    ]
    return ToolResult(
        summary=f"offered {len(items)} next steps",
        wire={
            "question": p.question[:200],
            "options": [{"letter": item["letter"], "title": item["title"]} for item in items],
        },
        ui={"choices": {"question": p.question, "options": items}},
    )
