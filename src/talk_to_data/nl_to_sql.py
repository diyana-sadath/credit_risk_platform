"""
nl_to_sql.py -- Convert natural language questions into validated SQLite
queries using the Groq API with DeepSeek-R1.

Core API:
    nl_to_sql(question: str) -> str

Usage (imported):
    from src.talk_to_data.nl_to_sql import nl_to_sql
    sql = nl_to_sql("How many applicants defaulted?")

Usage (standalone):
    python src/talk_to_data/nl_to_sql.py "How many applicants defaulted?"
"""

import os
import re
import sys

from dotenv import load_dotenv
from groq import Groq

# Load .env if present
load_dotenv()

# ---------------------------------------------------------------------------
# Import the system prompt
# ---------------------------------------------------------------------------

try:
    from src.talk_to_data.prompt_templates import SYSTEM_PROMPT
except ImportError:
    from prompt_templates import SYSTEM_PROMPT

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 512
INVALID_QUERY = "INVALID_QUERY"
UNABLE_TO_QUERY = "UNABLE_TO_QUERY"

# Forbidden SQL keywords (whole-word, case-insensitive)
_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|ATTACH|DETACH|REPLACE|TRUNCATE)\b",
    re.IGNORECASE,
)

# Regex to strip DeepSeek-R1 <think>...</think> reasoning blocks
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


# ---------------------------------------------------------------------------
# Response cleaning
# ---------------------------------------------------------------------------


def _strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> reasoning blocks from DeepSeek-R1 output."""
    return _THINK_BLOCK.sub("", text).strip()


def _sanitise_response(raw: str) -> str:
    """Clean the raw LLM response down to a plain SQL string."""
    text = _strip_think_blocks(raw)

    # Remove markdown fences: ```sql ... ```
    text = re.sub(r"^```(?:sql)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    # Remove leading labels like "SQL:" or "Query:"
    text = re.sub(r"^(?:sql|query)\s*:\s*", "", text, flags=re.IGNORECASE)

    # Trim whitespace and trailing semicolons
    text = text.strip().rstrip(";")

    return text


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_sql(sql: str) -> str:
    """Validate a SQL string for safety. Returns the SQL if valid, or a
    sentinel string (INVALID_QUERY / UNABLE_TO_QUERY) if not."""

    # LLM's own refusal signal
    if sql.upper().strip() == UNABLE_TO_QUERY:
        return UNABLE_TO_QUERY

    # Must contain SELECT
    if not re.search(r"\bSELECT\b", sql, re.IGNORECASE):
        return INVALID_QUERY

    # Must not contain forbidden keywords
    if _FORBIDDEN_KEYWORDS.search(sql):
        return INVALID_QUERY

    # Reject multiple statements (semicolons were already stripped from the
    # end; any remaining one means multiple statements)
    if ";" in sql:
        return INVALID_QUERY

    return sql


# ---------------------------------------------------------------------------
# Core API
# ---------------------------------------------------------------------------


def nl_to_sql(question: str) -> str:
    """Convert a natural language question into a validated SQLite query.

    Parameters
    ----------
    question : str
        The user's question in plain English.

    Returns
    -------
    str
        A validated SQL SELECT query, or ``INVALID_QUERY`` /
        ``UNABLE_TO_QUERY`` if the question cannot be converted safely.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. "
            "Export it as an environment variable or add it to a .env file."
        )

    try:
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
        )

        raw_text = response.choices[0].message.content
    except Exception as exc:
        print(f"[nl_to_sql] Groq API error: {exc}", file=sys.stderr)
        return INVALID_QUERY

    # Clean and validate
    sql = _sanitise_response(raw_text)
    sql = validate_sql(sql)

    return sql


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python nl_to_sql.py "<your question>"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    print(f"Question : {question}")
    print(f"Model    : {MODEL}")
    print()

    sql = nl_to_sql(question)

    if sql in (INVALID_QUERY, UNABLE_TO_QUERY):
        print(f"Result   : {sql}")
    else:
        print(f"SQL      :\n{sql}")


if __name__ == "__main__":
    main()
