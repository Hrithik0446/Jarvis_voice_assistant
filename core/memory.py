"""Persistent local long-term memory store for Jarvis."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from datetime import datetime
from functools import wraps
from pathlib import Path

from config.settings import CONVERSATION_HISTORY_PATH, MEMORY_FILE_PATH

_lock = threading.Lock()
_VALID_CATEGORIES = {"profile", "preference", "schedule", "project", "note", "general"}


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


_UNAVAILABLE = "Saved memories are unavailable. No changes were made."


def _handle_storage_errors(fallback):
    """Keep the conversation running without treating unreadable data as empty."""
    def decorate(func):
        @wraps(func)
        def guarded(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except (OSError, ValueError, RecursionError) as error:
                logging.warning("Memory operation %s failed: %s", func.__name__, error)
                return fallback
        return guarded
    return decorate


def _load_data(path: Path, key: str = "memories") -> dict:
    try:
        source = path.open("r", encoding="utf-8")
    except FileNotFoundError:
        # Only a missing file permits starting a new store.
        if path.is_symlink():
            raise
        return {key: []}
    with source:
        data = json.load(source)

    if not isinstance(data, dict) or not isinstance(data.get(key), list):
        raise ValueError(f"Invalid {key} store in {path.name}")
    field = "fact" if key == "memories" else "summary"
    for item in data[key]:
        if not isinstance(item, dict) or not isinstance(item.get(field), str):
            raise ValueError(f"Invalid {field} in {path.name}")
        if key == "memories" and type(item.get("id", 0)) is not int:
            raise ValueError(f"Invalid memory ID in {path.name}")
    return data


def _save_data(data: dict, path: Path = MEMORY_FILE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


@_handle_storage_errors(_UNAVAILABLE)
def remember_fact(fact: str, category: str = "general", path: Path = MEMORY_FILE_PATH) -> str:
    """Save a personal fact, preference, reminder, or context into long-term memory.

    Args:
        fact: A clear, self-contained statement to remember (e.g., 'User's favorite color is blue').
        category: One of 'profile', 'preference', 'schedule', 'project', 'note', or 'general'.
    """
    cleaned = (fact or "").strip()
    if not cleaned:
        return "Nothing to remember."

    cat = (category or "general").strip().lower()
    if cat not in _VALID_CATEGORIES:
        cat = "general"

    now = datetime.now().isoformat(timespec="seconds")
    new_tokens = _tokenize(cleaned)

    with _lock:
        data = _load_data(path)
        memories = data["memories"]

        # Avoid near-duplicate entries
        for item in memories:
            existing_fact = item.get("fact", "")
            if existing_fact.lower() == cleaned.lower():
                item["updated_at"] = now
                item["category"] = cat
                _save_data(data, path)
                return f"Already remembered: {cleaned}"

            existing_tokens = _tokenize(existing_fact)
            if new_tokens and existing_tokens:
                overlap = len(new_tokens & existing_tokens) / max(len(new_tokens), len(existing_tokens))
                if overlap >= 0.85:
                    item["fact"] = cleaned
                    item["category"] = cat
                    item["updated_at"] = now
                    _save_data(data, path)
                    return f"Updated memory: {cleaned}"

        next_id = max((m.get("id", 0) for m in memories), default=0) + 1
        memories.append(
            {
                "id": next_id,
                "fact": cleaned,
                "category": cat,
                "created_at": now,
                "updated_at": now,
            }
        )
        _save_data(data, path)

    print(f"\n [Memory Saved] ({cat}) {cleaned}")
    return f"Remembered: {cleaned}"


@_handle_storage_errors(_UNAVAILABLE)
def recall_memories(query: str = "", path: Path = MEMORY_FILE_PATH) -> str:
    """Search long-term memory for saved facts matching a topic or query.

    Args:
        query: Keywords or topic to search for (leave empty to list recent memories).
    """
    with _lock:
        memories = _load_data(path)["memories"]

    if not memories:
        return "No memories saved yet."

    q = (query or "").strip()
    if not q:
        recent = memories[-15:]
        return "\n".join(f"- [{m.get('category', 'general')}] {m.get('fact', '')}" for m in recent)

    q_tokens = _tokenize(q)
    scored: list[tuple[int, dict]] = []
    for m in memories:
        fact_text = m.get("fact", "")
        cat_text = m.get("category", "")
        tokens = _tokenize(f"{fact_text} {cat_text}")
        score = len(q_tokens & tokens)
        if q.lower() in fact_text.lower():
            score += 3
        if score > 0:
            scored.append((score, m))

    if not scored:
        return f"No saved memories found matching '{q}'."

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top = [m for _, m in scored[:10]]
    return "\n".join(f"- [{m.get('category', 'general')}] {m.get('fact', '')}" for m in top)


@_handle_storage_errors(_UNAVAILABLE)
def forget_fact(query: str, path: Path = MEMORY_FILE_PATH) -> str:
    """Remove saved memory entries matching the given keywords or description.

    Args:
        query: Keywords describing the memory to forget/delete.
    """
    q = (query or "").strip()
    if not q:
        return "Please specify what you want me to forget."

    q_tokens = _tokenize(q)
    removed: list[str] = []

    with _lock:
        data = _load_data(path)
        kept = []
        for m in data["memories"]:
            fact_text = m.get("fact", "")
            tokens = _tokenize(fact_text)
            is_match = (q.lower() in fact_text.lower()) or (
                bool(q_tokens) and len(q_tokens & tokens) >= max(1, min(2, len(q_tokens)))
                and len(q_tokens & tokens) / len(q_tokens) >= 0.6
            )
            if is_match:
                removed.append(fact_text)
            else:
                kept.append(m)

        if removed:
            data["memories"] = kept
            _save_data(data, path)

    if not removed:
        return f"No saved memory matched '{q}'."

    print(f"\n [Memory Forgotten] {', '.join(removed)}")
    return f"Forgotten: {'; '.join(removed)}"


@_handle_storage_errors("")
def get_memory_context(max_items: int = 25, path: Path = MEMORY_FILE_PATH) -> str:
    """Format saved memories into a compact block for system prompt injection."""
    with _lock:
        memories = _load_data(path)["memories"]

    if not memories:
        return ""

    recent = memories[-max_items:]
    lines = [f"- [{m.get('category', 'general')}] {m.get('fact', '')}" for m in recent]
    return "SAVED USER MEMORIES (use naturally when relevant):\n" + "\n".join(lines)


def _summarize_turns_with_gemini(turns: list[tuple[str, str]]) -> str | None:
    """Summarize a conversation session into 2-3 concise sentences using Gemini."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("AI_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types

        transcript = "\n".join(f"User: {u}\nJarvis: {a}" for u, a in turns[-20:])
        client = genai.Client(api_key=api_key)
        for model_name in ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-flash"):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=(
                        "Summarize the following voice conversation in 2-3 concise sentences, "
                        "focusing on key topics, decisions, and what the user talked about:\n\n"
                        f"{transcript}"
                    ),
                    config=types.GenerateContentConfig(max_output_tokens=120, temperature=0.3),
                )
                text = (resp.text or "").strip()
                if text:
                    return text
            except Exception as e:
                if any(k in str(e).lower() for k in ("429", "quota", "resource_exhausted", "not_found")):
                    continue
                break
        return None
    except Exception:
        return None


@_handle_storage_errors(None)
def save_conversation_summary(
    turns: list[tuple[str, str]], path: Path = CONVERSATION_HISTORY_PATH
) -> None:
    """Save a concise summary of a finished conversation session to local history."""
    cleaned_turns = [(u.strip(), a.strip()) for u, a in turns if u.strip() or a.strip()]
    if not cleaned_turns:
        return

    summary = _summarize_turns_with_gemini(cleaned_turns)
    if not summary:
        # Offline/API fallback: compact snippet of recent turns
        snippet = "; ".join(f"User: {u} | Jarvis: {a}" for u, a in cleaned_turns[-3:])
        summary = snippet[:400]

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with _lock:
        data = _load_data(path, "sessions")
        data["sessions"].append({"timestamp": now, "summary": summary})
        data["sessions"] = data["sessions"][-20:]

        _save_data(data, path)

    print(f"\n [Conversation Saved] {summary}")


@_handle_storage_errors("")
def get_recent_conversations_context(
    max_sessions: int = 5, path: Path = CONVERSATION_HISTORY_PATH
) -> str:
    """Format recent session summaries for injection into system_instruction."""
    with _lock:
        sessions = _load_data(path, "sessions")["sessions"]

    if not sessions:
        return ""

    recent = sessions[-max_sessions:]
    lines = [f"- [{s.get('timestamp', '')}] {s.get('summary', '')}" for s in recent]
    return "RECENT CONVERSATION HISTORY (what you and the user talked about recently):\n" + "\n".join(lines)
