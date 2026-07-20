import json
import re


def parse_llm_json(raw: str) -> dict:
    """Strips markdown code fences and falls back to regex-extracting
    the first {...} block — LLMs don't reliably obey "no markdown"."""

    clean = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()

    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        match = re.search(r'\{[\s\S]*\}', clean)
        if match:
            return json.loads(match.group())
        raise ValueError(f"Cannot parse JSON: {raw[:300]}")
