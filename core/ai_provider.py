"""Dynamic multi-provider AI interface for Jarvis (Gemini, Groq, OpenAI, Ollama, DeepSeek, & OpenAI-compatible)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI


class AIConfigurationError(RuntimeError):
    """Raised when the selected AI provider is not configured correctly."""


@dataclass
class AssistantAI:
    provider: str
    model: str
    _client: Any
    _chat: Any = field(default=None, init=False)

    @classmethod
    def from_environment(cls) -> "AssistantAI":
        """Dynamically detect and configure the AI provider based on environment variables."""
        from dotenv import load_dotenv
        load_dotenv()

        provider = os.getenv("AI_PROVIDER", "auto").strip().lower()
        api_key = os.getenv("AI_API_KEY", "").strip()
        base_url = os.getenv("AI_BASE_URL", "").strip()
        model = os.getenv("AI_MODEL", "").strip()

        # Support direct provider key shortcuts
        if not api_key:
            if os.getenv("GROQ_API_KEY"):
                api_key = os.getenv("GROQ_API_KEY", "").strip()
                if provider == "auto":
                    provider = "groq"
            elif os.getenv("GEMINI_API_KEY"):
                api_key = os.getenv("GEMINI_API_KEY", "").strip()
                if provider == "auto":
                    provider = "google"
            elif os.getenv("OPENAI_API_KEY"):
                api_key = os.getenv("OPENAI_API_KEY", "").strip()
                if provider == "auto":
                    provider = "openai"
            elif os.getenv("DEEPSEEK_API_KEY"):
                api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
                if provider == "auto":
                    provider = "deepseek"
            elif os.getenv("OPENROUTER_API_KEY"):
                api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
                if provider == "auto":
                    provider = "openrouter"

        # Auto-detect provider by API key prefix or local settings
        if provider == "auto":
            if api_key.startswith("gsk_"):
                provider = "groq"
            elif api_key.startswith("AIza") or api_key.startswith("AQ."):
                provider = "google"
            elif api_key.startswith("sk-or-"):
                provider = "openrouter"
            elif api_key.startswith("sk-"):
                provider = "openai"
            elif base_url:
                provider = "openai_compatible"
            elif api_key:
                # Default to google if key looks like Gemini, else openai
                provider = "google" if len(api_key) == 39 else "openai"
            else:
                provider = "google"

        # Check for local offline Ollama (requires no internet)
        if provider == "ollama":
            base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            client = OpenAI(api_key="ollama", base_url=base_url)
            model = model or "llama3.2"
            return cls(provider, model, client)

        if not api_key:
            raise AIConfigurationError(
                "No AI API key found. Paste your API key (Gemini, Groq, OpenAI, etc.) in .env as AI_API_KEY."
            )

        # Provider configurations
        defaults = {
            "google": ("gemini-3.5-flash-lite", None),
            "groq": ("llama-3.3-70b-versatile", "https://api.groq.com/openai/v1"),
            "openai": ("gpt-4o-mini", "https://api.openai.com/v1"),
            "deepseek": ("deepseek-chat", "https://api.deepseek.com/v1"),
            "openrouter": ("meta-llama/llama-3.3-70b-instruct", "https://openrouter.ai/api/v1"),
        }

        default_model, default_url = defaults.get(provider, ("gpt-4o-mini", base_url or "https://api.openai.com/v1"))
        active_model = model or default_model
        active_url = base_url or default_url

        if provider == "google":
            try:
                from google import genai
            except ImportError as error:
                raise AIConfigurationError(
                    "Google Gemini support is not installed. Run: "
                    ".\\.venv\\Scripts\\python.exe -m pip install google-genai"
                ) from error
            return cls(provider, active_model, genai.Client(api_key=api_key))

        # All other providers use the OpenAI-compatible client
        client = OpenAI(api_key=api_key, base_url=active_url)
        return cls(provider, active_model, client)

    def reset(self) -> None:
        """Reset the conversation context."""
        self._chat = None

    def reply(self, messages: list[dict[str, str]]) -> str | None:
        """Return response while preserving complete multi-turn conversation context."""
        if self.provider == "google":
            return self._google_reply(messages)
        return self._openai_reply(messages)

    def _google_reply(self, messages: list[dict[str, str]]) -> str | None:
        """Google Gemini chat preserving full conversation history with fast real-time response."""
        from google.genai import types

        system_instruction = next(
            (msg["content"] for msg in messages if msg["role"] == "system"),
            None,
        )

        conversation = [msg for msg in messages if msg["role"] in ("user", "assistant")]
        if not conversation:
            return None

        # Keep last 20 conversation turns for fast turnaround and optimal context
        trimmed = conversation[-20:]

        contents = []
        for msg in trimmed:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg["content"])]
                )
            )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            max_output_tokens=90,
            temperature=0.7,
        )

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
            return (response.text or "").strip() or None
        except Exception:
            # Fallback if a specific turn triggered an issue: send latest user message directly
            latest_msg = conversation[-1]["content"]
            response = self._client.models.generate_content(
                model=self.model,
                contents=[types.Content(role="user", parts=[types.Part.from_text(text=latest_msg)])],
                config=config,
            )
            return (response.text or "").strip() or None

    def _openai_reply(self, messages: list[dict[str, str]]) -> str | None:
        """OpenAI/Groq/Ollama inference natively passing complete messages history."""
        # Keep system prompt plus last 20 conversation turns for optimal token speed
        system_msgs = [m for m in messages if m["role"] == "system"]
        conversation = [m for m in messages if m["role"] in ("user", "assistant")]
        trimmed = conversation[-20:] if len(conversation) > 20 else conversation
        payload = system_msgs + trimmed

        response = self._client.chat.completions.create(
            model=self.model,
            messages=payload,
            max_tokens=100,
            temperature=0.7,
        )
        return (response.choices[0].message.content or "").strip() or None
