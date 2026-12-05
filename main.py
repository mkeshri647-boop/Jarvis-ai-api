
import os
import json
import urllib.request
import urllib.error

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="JARVIS AI API")


class ChatRequest(BaseModel):
    message: str
    language: str = "hi"
    provider: str = "auto"


# Provider order for automatic mode
PROVIDER_ORDER = ["groq", "gemini", "claude"]


def post_json(url: str, headers: dict, payload: dict):
    """Send a JSON POST request to an AI provider."""

    body = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=body,
        headers={
            **headers,
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=35) as response:
            return json.loads(response.read().decode("utf-8"))

    except Exception as error:
        raise RuntimeError("AI provider request failed") from error


def get_system_prompt(language: str):
    reply_language = (
        "Hindi" if language.lower().startswith("hi")
        else "English"
    )

    return (
        "You are JARVIS, an intelligent personal AI assistant. "
        "Reply naturally in " + reply_language + ". "
        "Be helpful, clear and concise. "
        "Address the user as Boss when natural. "
        "If asked the user's name, answer ML AMIT. "
        "Do not claim to perform phone actions unless they were actually performed."
    )


def ask_groq(message: str, language: str):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("Groq key is not configured")

    model = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b"
    )

    result = post_json(
        "https://api.groq.com/openai/v1/chat/completions",
        {
            "Authorization": "Bearer " + api_key
        },
        {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": get_system_prompt(language)
                },
                {
                    "role": "user",
                    "content": message
                }
            ],
            "max_completion_tokens": 800
        }
    )

    reply = result["choices"][0]["message"]["content"]

    if not reply:
        raise RuntimeError("Groq returned an empty reply")

    return reply, model


def ask_gemini(message: str, language: str):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("Gemini key is not configured")

    model = os.getenv(
        "GEMINI_MODEL",
        "gemini-2.5-flash"
    )

    result = post_json(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        + model + ":generateContent",
        {
            "x-goog-api-key": api_key
        },
        {
            "systemInstruction": {
                "parts": [
                    {
                        "text": get_system_prompt(language)
                    }
                ]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": message
                        }
                    ]
                }
            ],
            "generationConfig": {
                "maxOutputTokens": 800
            }
        }
    )

    reply = (
        result["candidates"][0]["content"]["parts"][0]["text"]
    )

    if not reply:
        raise RuntimeError("Gemini returned an empty reply")

    return reply, model


def ask_claude(message: str, language: str):
    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        raise RuntimeError("Claude key is not configured")

    model = os.getenv(
        "CLAUDE_MODEL",
        "claude-sonnet-5"
    )

    result = post_json(
        "https://api.anthropic.com/v1/messages",
        {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01"
        },
        {
            "model": model,
            "max_tokens": 800,
            "system": get_system_prompt(language),
            "messages": [
                {
                    "role": "user",
                    "content": message
                }
            ]
        }
    )

    reply = "".join(
        block.get("text", "")
        for block in result.get("content", [])
        if block.get("type") == "text"
    )

    if not reply:
        raise RuntimeError("Claude returned an empty reply")

    return reply, model


PROVIDERS = {
    "groq": ask_groq,
    "gemini": ask_gemini,
    "claude": ask_claude
}


@app.get("/")
def home():
    return {
        "status": "online",
        "name": "JARVIS AI",
        "mode": "automatic and manual"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/chat")
def chat(data: ChatRequest):

    message = data.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message is empty"
        )

    selected = data.provider.strip().lower()

    # Automatic mode
    if selected in ("auto", "automatic"):
        available = [
            name for name in PROVIDER_ORDER
            if os.getenv({
                "groq": "GROQ_API_KEY",
                "gemini": "GEMINI_API_KEY",
                "claude": "ANTHROPIC_API_KEY"
            }[name])
        ]

        if not available:
            raise HTTPException(
                status_code=503,
                detail="No AI provider is configured"
            )

        last_error = None

        for name in available:
            try:
                reply, model = PROVIDERS[name](
                    message,
                    data.language
                )

                return {
                    "reply": reply,
                    "provider": name,
                    "model": model
                }

            except Exception as error:
                last_error = error
                continue

        raise HTTPException(
            status_code=502,
            detail="All configured AI providers are temporarily unavailable"
        )

    # Manual mode
    if selected not in PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail="Invalid provider. Use auto, groq, gemini or claude."
        )

    try:
        reply, model = PROVIDERS[selected](
            message,
            data.language
        )

        return {
            "reply": reply,
            "provider": selected,
            "model": model
        }

    except Exception:
        raise HTTPException(
            status_code=502,
            detail=selected + " AI service is temporarily unavailable"
)
    
