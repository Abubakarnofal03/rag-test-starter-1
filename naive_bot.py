"""
naive_bot.py — Synchronous CLI chatbot (starter / intentionally inefficient).

Problems to fix (your task):
  1. Reads the ENTIRE kb_data.txt on every single prompt  →  replace with RAG
  2. No conversation memory                               →  add sliding-window history
  3. Synchronous / blocking                               →  refactor to async FastAPI
  4. No chunking or vector search                         →  implement FAISS index
"""

import os
import sys
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL = os.getenv("MODEL_NAME", "qwen/qwen3-30b-a3b-instruct:free")
KB_PATH = os.path.join(os.path.dirname(__file__), "kb_data.txt")

if not API_KEY:
    sys.exit(
        "ERROR: OPENROUTER_API_KEY is not set.\n"
        "Copy .env.example to .env and fill in your key."
    )

# ---------------------------------------------------------------------------
# OpenAI-compatible client pointed at OpenRouter
# ---------------------------------------------------------------------------
client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1",
)


# ---------------------------------------------------------------------------
# Intentionally naive helpers
# ---------------------------------------------------------------------------

def load_entire_knowledge_base() -> str:
    """Read the WHOLE file into memory on every call. This is the anti-pattern
    the candidate must replace with a chunked FAISS vector search."""
    with open(KB_PATH, "r", encoding="utf-8") as fh:
        return fh.read()


def build_prompt(user_question: str, knowledge_base: str) -> list[dict]:
    """No memory: each call is a fresh, stateless two-message conversation."""
    system_prompt = (
        "You are a helpful HR assistant for Acme Corporation. "
        "Answer the employee's question using ONLY the information in the "
        "knowledge base provided below. If the answer is not in the knowledge "
        "base, say so clearly.\n\n"
        "=== KNOWLEDGE BASE (entire file) ===\n"
        f"{knowledge_base}\n"
        "=== END OF KNOWLEDGE BASE ==="
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_question},
    ]


def ask(user_question: str) -> str:
    """Send one question; load the full KB; return the assistant reply."""
    kb = load_entire_knowledge_base()          # ← inefficient: full file every time
    messages = build_prompt(user_question, kb)  # ← inefficient: no memory / no RAG

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# CLI loop
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  Acme HR Chatbot  (naive / no-memory prototype)")
    print(f"  Model : {MODEL}")
    print(f"  KB    : {KB_PATH}")
    print("  Type  : 'exit' or 'quit' to stop")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        print("Bot: (thinking…)")
        try:
            reply = ask(user_input)
            print(f"Bot: {reply}")
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] {exc}")


if __name__ == "__main__":
    main()
