"""
query_runner.py -- Execute SQL on the credit_risk.db SQLite database and
summarise results using the Groq API (llama-3.3-70b-versatile).

Core API:
    run_query(sql: str) -> tuple[pd.DataFrame, str]

Usage (imported):
    from src.talk_to_data.query_runner import run_query
    df, summary = run_query("SELECT COUNT(*) FROM application_train LIMIT 100")

Usage (standalone demo):
    python src/talk_to_data/query_runner.py
"""

import os
import re
import sqlite3
import sys

import pandas as pd
from dotenv import load_dotenv
from groq import Groq

# Load .env if present
load_dotenv()

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.normpath(os.path.join(_THIS_DIR, os.pardir, os.pardir))
DB_PATH = os.path.join(PROJECT_ROOT, "data", "credit_risk.db")

# ---------------------------------------------------------------------------
# Import nl_to_sql for the demo
# ---------------------------------------------------------------------------

try:
    from src.talk_to_data.nl_to_sql import nl_to_sql
except ImportError:
    from nl_to_sql import nl_to_sql

# ---------------------------------------------------------------------------
# Summarisation constants
# ---------------------------------------------------------------------------

_SUMMARY_MODEL = "llama-3.3-70b-versatile"


# ---------------------------------------------------------------------------
# Summarisation helpers
# ---------------------------------------------------------------------------


def _basic_summary(df: pd.DataFrame) -> str:
    """Generate a simple rule-based summary as a fallback."""
    if df.empty:
        return "Query returned no results."

    # Single scalar result (e.g., COUNT(*))
    if df.shape == (1, 1):
        return f"Result: {df.iloc[0, 0]}"

    return f"Query returned {len(df)} rows and {len(df.columns)} columns."


def _cleanup_summary(text: str, df: pd.DataFrame) -> str:
    """Post-process the LLM summary to fix common quality issues.

    Applied after all other processing, this function:
    - Strips broken fragments like "The 0,"
    - Normalises whitespace
    - Fixes orphan punctuation
    - Drops incomplete trailing sentences
    - Corrects hallucinated row counts
    """
    # 1. Replace literal {len(df)} placeholders the LLM sometimes echoes
    text = text.replace("{len(df)}", str(len(df)))

    # 2. Fix hallucinated row counts: replace "X rows" with actual count
    text = re.sub(
        r"\b\d+\s+rows?\b",
        f"{len(df)} records",
        text,
        flags=re.IGNORECASE,
    )

    # 3. Remove broken fragments: "The 0," / "The 1," / standalone numbers
    #    at the start of a sentence followed by a comma
    text = re.sub(r"\bThe\s+\d+\s*,\s*", "", text)

    # 4. Remove "the <column_name> has..." with a broken article
    #    e.g., "the Higher education has" -> "Higher education has"
    text = re.sub(r"\bthe\s+([A-Z])", r"\1", text)

    # 5. Collapse multiple whitespace (spaces, tabs) into a single space
    text = re.sub(r"[ \t]+", " ", text)

    # 6. Fix orphan punctuation: " ," -> "," / " ." -> "."
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)

    # 7. Ensure a single space after sentence-ending punctuation
    text = re.sub(r"([.!?])([A-Z])", r"\1 \2", text)

    # 8. Remove empty parentheses or brackets
    text = re.sub(r"\(\s*\)|\[\s*\]", "", text)

    # 9. Drop incomplete trailing sentence (no period at end)
    text = text.strip()
    if text and text[-1] not in ".!?\"')":
        # Find the last complete sentence
        last_period = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
        if last_period > 0:
            text = text[: last_period + 1]

    # 10. Final trim
    text = text.strip()

    # 11. If cleanup ate everything, fall back
    if not text:
        return _basic_summary(df)

    return text


def _summarise_with_llm(df: pd.DataFrame) -> str:
    """Summarise query results using Groq (llama-3.3-70b-versatile).

    Falls back to _basic_summary if the API key is missing or the call fails.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return _basic_summary(df)

    if df.empty:
        return "Query returned no results."

    if df.shape == (1, 1):
        try:
            return f"Result: {df.iloc[0, 0]:,.0f}"
        except (ValueError, TypeError):
            return f"Result: {df.iloc[0, 0]}"

    try:
        client = Groq(api_key=api_key)

        data_string = df.head(50).to_string(index=False)

        response = client.chat.completions.create(
            model=_SUMMARY_MODEL,
            max_tokens=256,
            messages=[
                {
                    "role": "system",
                    "content": "You are a data analyst assistant.",
                },
                {
                    "role": "user",
                    "content": (
                        "Summarize this query result in 2-3 concise sentences "
                        "for a business analyst. STRICT RULES:\n"
                        "- Use ONLY the data shown below\n"
                        "- Do NOT assume or invent numbers\n"
                        "- If only partial data is shown, say 'based on the displayed rows'\n"
                        "- Be precise and avoid filler language\n"
                        "- Do NOT compute or infer unique counts, frequencies, "
                        "or aggregates unless explicitly shown in the data\n\n"
                        "Here are the first rows:\n"
                        f"{data_string}"
                    ),
                },
            ],
        )

        summary = response.choices[0].message.content.strip()

        # Post-process for quality
        summary = _cleanup_summary(summary, df)

        return summary

    except Exception as exc:
        print(f"[query_runner] Groq summarisation error: {exc}", file=sys.stderr)
        return _basic_summary(df)


# ---------------------------------------------------------------------------
# Core API
# ---------------------------------------------------------------------------


def run_query(sql: str) -> tuple[pd.DataFrame, str]:
    """Execute a SQL query on the credit_risk.db database.

    Parameters
    ----------
    sql : str
        A validated SELECT query to execute.

    Returns
    -------
    tuple[pd.DataFrame, str]
        (result_dataframe, business_summary)
        On error, returns (empty DataFrame, error message).
    """
    if not os.path.isfile(DB_PATH):
        return pd.DataFrame(), f"Database not found: {DB_PATH}"

    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query(sql, conn)
        conn.close()
    except Exception as exc:
        return pd.DataFrame(), f"SQL execution error: {exc}"

    if df.empty:
        return df, "Query returned no results."

    # Summarise with Groq LLM
    summary = _summarise_with_llm(df)

    return df, summary


# ---------------------------------------------------------------------------
# Demo / testing
# ---------------------------------------------------------------------------

_TEST_QUESTIONS = [
    "How many applicants defaulted?",
    "What is the average income of defaulters vs non-defaulters?",
    "How many applicants own a car?",
    "What is the most common education type?",
    "Show me applicants with income above 200000",
]


def main() -> None:
    print("=" * 70)
    print("  Talk-to-Data Module -- End-to-End Test")
    print("=" * 70)

    for i, question in enumerate(_TEST_QUESTIONS, 1):
        print(f"\n{'─' * 70}")
        print(f"[{i}/{len(_TEST_QUESTIONS)}] Question: {question}")
        print(f"{'─' * 70}")

        # 1. Generate SQL
        sql = nl_to_sql(question)
        print(f"\nGenerated SQL:\n  {sql}")

        if sql in ("INVALID_QUERY", "UNABLE_TO_QUERY"):
            print(f"\n  -> Skipping execution ({sql})")
            continue

        # 2. Execute and summarise
        df, summary = run_query(sql)

        # 3. Print results
        print(f"\nResult ({len(df)} rows):")
        print(df.head(3).to_string(index=False))

        print(f"\nSummary:\n  {summary}")

    print(f"\n{'=' * 70}")
    print("  All tests complete.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
