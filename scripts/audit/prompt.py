"""抽查评审共用的提示词与解析。评审者看不到我们的 Φ 标签。"""
import json
import re

LABELS = ("PROGRESS", "NO_CHANGE", "REGRESS")
OURS_TO_JUDGE = {"progress": "PROGRESS", "neutral": "NO_CHANGE", "regress": "REGRESS"}

SYSTEM = (
    "You are an expert Minecraft player auditing short clips of an AI agent. "
    "Judge only what the frames and the action summary show."
)


def build_prompt(item: dict) -> str:
    where = ("The agent is working inside a container GUI (inventory crafting grid, crafting table, or furnace); "
             "mouse movement moves the cursor." if item["gui"] else
             "The agent is in the 3D world; mouse movement rotates the camera.")
    return f"""Task given to the agent: "{item['task']}".
The image shows three frames from one segment of {item['n_steps']} game ticks (about {item['seconds']} s): START | MIDDLE | END.
{where}
Actions during the segment: {item['actions']}.

Question: comparing END with START, did the agent's situation get closer to completing the task, stay about the same, or get further from completing it?
Things that count as getting closer: finding / approaching / aiming at the target block or mob; a target block cracking or breaking; hitting the target mob;
opening the correct crafting station; placing the correct ingredients in the correct grid slots (recipe shape matters); the crafting result appearing;
putting the right item into the furnace input and a valid fuel into the fuel slot; smelting progress (arrow filling); the result appearing.
Things that count as getting further: moving away from or losing sight of the target; removing correctly placed ingredients; putting wrong items into the grid;
closing the GUI or opening the wrong station; taking damage.
Necessary waiting (e.g. the furnace is smelting) counts as getting closer if the progress visibly advanced.

Answer with a single JSON object and nothing else:
{{"label": "PROGRESS" | "NO_CHANGE" | "REGRESS", "confidence": 1-5, "reason": "<one short sentence>"}}"""


JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(LABELS)},
        "confidence": {"type": "integer"},
        "reason": {"type": "string"},
    },
    "required": ["label", "confidence", "reason"],
    "additionalProperties": False,
}


def parse_answer(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            j = json.loads(m.group(0))
            if j.get("label") in LABELS:
                return j
        except json.JSONDecodeError:
            pass
    for lab in LABELS:
        if lab in (text or ""):
            return {"label": lab, "confidence": None, "reason": "parsed from free text"}
    return {"label": None, "confidence": None, "reason": f"unparseable: {str(text)[:200]}"}
