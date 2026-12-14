"""
Reliable AI JSON Response Generator
Uses Gemini to generate data that conforms to a Pydantic schema.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Literal

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, ConfigDict, Field, ValidationError

load_dotenv()

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
MAX_ATTEMPTS = int(os.getenv("MAX_ATTEMPTS", "3"))


class StudyPlan(BaseModel):
    """The exact structure our application accepts from Gemini."""

    model_config = ConfigDict(extra="forbid")

    topic: str = Field(min_length=3, max_length=100)
    difficulty: Literal["beginner", "intermediate", "advanced"]
    estimated_hours: int = Field(ge=1, le=100)
    learning_goals: list[str] = Field(min_length=1, max_length=5)
    resources: list[str] = Field(min_length=1, max_length=5)


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env "
            "and add your Gemini API key."
        )
    return genai.Client(api_key=api_key)


def request_structured_output(client: genai.Client, topic: str, repair_note: str = "") -> str:
    """Ask Gemini for JSON matching StudyPlan. Returns the model's text."""
    prompt = f"""
Create a practical study plan for this topic: {topic!r}.
Follow the response schema supplied with this request. Return only the structured response.
{repair_note}
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": StudyPlan,
            "temperature": 0.2,
        },
    )
    if not response.text:
        raise ValueError("Gemini returned an empty response.")
    return response.text


def generate_valid_study_plan(topic: str, max_attempts: int = MAX_ATTEMPTS) -> StudyPlan:
    """
    Generate, parse and validate output.
    If parsing/validation fails, retry with repair feedback.
    Always returns a validated StudyPlan or raises a clear exception.
    """
    if not topic.strip():
        raise ValueError("Topic cannot be empty.")
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    client = get_client()
    repair_note = ""
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            raw_json = request_structured_output(client, topic.strip(), repair_note)
            # Explicit parsing + validation: never trust model output blindly.
            parsed = json.loads(raw_json)
            return StudyPlan.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            repair_note = (
                "\nYour previous output failed validation. Fix these issues and "
                "return a complete corrected JSON object:\n"
                f"{str(exc)[:1500]}\n"
            )
            print(f"[Attempt {attempt}/{max_attempts}] Invalid output: {exc}", file=sys.stderr)
        except Exception as exc:
            # API/network errors are retried too, but do not expose credentials.
            last_error = exc
            repair_note = (
                "\nThe previous generation attempt failed. Try again and return "
                "a complete JSON object matching the schema."
            )
            print(f"[Attempt {attempt}/{max_attempts}] Request error: {exc}", file=sys.stderr)

    raise RuntimeError(
        f"Could not obtain valid structured output after {max_attempts} attempts. "
        f"Last error: {last_error}"
    )


def main() -> None:
    topic = " ".join(sys.argv[1:]).strip()
    if not topic:
        topic = input("Enter a study topic: ").strip()

    try:
        result = generate_valid_study_plan(topic)
        # Print only valid JSON to stdout (easy for another program to consume).
        print(result.model_dump_json(indent=2))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
