
import os
import json
import logging
import urllib.request
import urllib.error

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("JARVIS")

app = FastAPI(title="JARVIS AI API")


class ChatRequest(BaseModel):
    message: str
    language: str = "hi"
    provider: str = "auto"


PROVIDER_ORDER = ["groq", "gemini", "claude"]

API_KEYS = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "claude": "ANTHROPIC_API_KEY"
}


def get_system_prompt(language):
    language = (language or "hi").lower()

    reply_language = (
        "Hindi" if language.startswith("hi")
        else "English"
    )

    return (
        "You are JARVIS, an intelligent personal AI assistant. "
        "Reply naturally in " + reply_language + ". "
        "Be helpful, clear and concise. "
        "Address the user as Boss when natural. "
        "If asked the user's name, answer ML AMIT. "
        "Never claim to perform phone actions unless they "
        "were actually performed."
    )


def post_json(url, headers, payload):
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
        with urllib.request.urlopen(
            request,
            timeout=35
        ) as response:
            return json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as error:
        error_body = error.read().decode(
            "utf-8",
            errors="ignore"
        )

        # Log provider error, never log API keys.
        logger.error(
            "Provider HTTP error %s: %s",
            error.code,
            error_body[:1000]
        )

        raise RuntimeError(
            "HTTP " + str(error.code) + ": " + error_body[:500]
        ) from error

    except urllib.error.URLError as error:
        logger.error(
            "Provider connection error: %s",
            str(error.reason)
        )
        raise RuntimeError(
            "Connection error: " + str(error.reason)
        ) from error

    except Exception as error:
        logger.exception("Provider request error")
        raise RuntimeError(
            "Request error: " + str(error)
        ) from error


def ask_groq(message, language):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing")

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

    choices = result.get("choices", [])

    if not choices:
        raise RuntimeError("Groq returned no choices")

    reply = choices[0].get(
        "message", {}
    ).get("content")

    if not reply:
        raise RuntimeError("Groq returned an empty reply")

    return reply, model


def ask_gemini(message, language):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing")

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

    candidates = result.get("candidates", [])

    if not candidates:
        raise RuntimeError(
            "Gemini returned no candidates: "
            + str(result.get("promptFeedback", {}))
        )

    parts = candidates[0].get(
        "content", {}
    ).get("parts", [])

    reply = "".join(
        part.get("text", "")
        for part in parts
    )

    if not reply:
        raise RuntimeError("Gemini returned an empty reply")

    return reply, model


def ask_claude(message, language):
    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing")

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
        "mode": "automatic and manual",
        "providers": list(PROVIDERS.keys())
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/providers")
def providers():
    return {
        name: bool(os.getenv(env_name))
        for name, env_name in API_KEYS.items()
    }


@app.post("/chat")
def chat(data: ChatRequest):
    message = data.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message is empty"
        )

    selected = (data.provider or "auto").strip().lower()

    # AUTOMATIC MODE
    if selected in ("auto", "automatic"):

        available = [
            name for name in PROVIDER_ORDER
            if os.getenv(API_KEYS[name])
        ]

        if not available:
            raise HTTPException(
                status_code=503,
                detail="No AI provider is configured"
            )

        errors = []

        for name in available:
            try:
                logger.info("Trying provider: %s", name)

                reply, model = PROVIDERS[name](
                    message,
                    data.language
                )

                logger.info(
                    "Provider succeeded: %s",
                    name
                )

                return {
                    "reply": reply,
                    "provider": name,
                    "model": model
                }

            except Exception as error:
                logger.exception(
                    "Provider failed: %s",
                    name
                )
                errors.append(name + ": " + str(error)[:300])

        raise HTTPException(
            status_code=502,
            detail={
                "message": "All configured AI providers failed",
                "errors": errors
            }
        )

    # MANUAL MODE
    if selected not in PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail="Use auto, groq, gemini or claude"
        )

    try:
        logger.info("Manual provider selected: %s", selected)

        reply, model = PROVIDERS[selected](
            message,
            data.language
        )

        return {
            "reply": reply,
            "provider": selected,
            "model": model
        }

    except Exception as error:
        logger.exception(
            "Manual provider failed: %s",
            selected
        )

        raise HTTPException(
            status_code=502,
            detail={
                "message": selected + " AI service failed",
                "error": str(error)[:500]
            }
    )
    
