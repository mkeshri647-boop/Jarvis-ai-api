
import os
import json
import logging
import re
import urllib.request
import urllib.error
import urllib.parse
import xml.etree.ElementTree as ET

from email.utils import parsedate_to_datetime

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


# ---------------- SYSTEM PROMPT ----------------

def get_system_prompt(language, news_mode=False):
    language = (language or "hi").lower()

    reply_language = (
        "Hindi" if language.startswith("hi")
        else "English"
    )

    prompt = (
        "You are JARVIS, an intelligent personal AI assistant. "
        "Reply naturally in " + reply_language + ". "
        "Be helpful, clear and concise. "
        "Address the user as Boss when natural. "
        "If asked the user's name, answer ML AMIT. "
        "Never claim to perform phone actions unless they "
        "were actually performed."
    )

    if news_mode:
        prompt += (
            " You are summarizing current news. "
            "Use only the supplied news search results for "
            "current factual claims. "
            "Do not invent headlines, dates, events or sources. "
            "If the results do not answer the question, say so. "
            "Clearly distinguish confirmed information from "
            "claims or developing reports. "
            "Give a short, easy-to-understand summary."
        )

    return prompt


# ---------------- HTTP REQUEST ----------------

def post_json(url, headers, payload):
    body = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=body,
        headers={
            **headers,
            "Content-Type": "application/json",
            "User-Agent": "JARVIS-AI-Assistant/1.0",
            "Accept": "application/json"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(
            request, timeout=45
        ) as response:
            return json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as error:
        error_body = error.read().decode(
            "utf-8", errors="ignore"
        )

        logger.error(
            "Provider HTTP error %s: %s",
            error.code,
            error_body[:1000]
        )

        raise RuntimeError(
            "HTTP " + str(error.code) +
            ": " + error_body[:500]
        ) from error

    except urllib.error.URLError as error:
        raise RuntimeError(
            "Connection error: " + str(error.reason)
        ) from error

    except Exception as error:
        logger.exception("Provider request error")
        raise RuntimeError(
            "Request error: " + str(error)
        ) from error


# ---------------- LIVE NEWS SEARCH ----------------

def is_news_request(message):
    text = message.lower()

    keywords = [
        "news", "khabar", "khabrein", "samachar",
        "taaza khabar", "taja khabar",
        "vartaman news", "current news",
        "latest news", "breaking news",
        "aaj ki news", "aaj ka samachar",
        "today news", "abhi ki khabar",
        "latest update", "current update"
    ]

    return any(word in text for word in keywords)


def search_news(message):
    text = message.lower()

    generic_words = [
        "aaj ki news", "aaj ki taaza khabar",
        "taja khabar", "taaza khabar",
        "latest news", "current news",
        "breaking news", "today news",
        "vartaman news", "samachar"
    ]

    if any(word in text for word in generic_words):
        query = "India Bihar latest news"
    else:
        query = message

    params = urllib.parse.urlencode({
        "q": query,
        "hl": "hi-IN",
        "gl": "IN",
        "ceid": "IN:hi"
    })

    url = (
        "https://news.google.com/rss/search?"
        + params
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 JARVIS-News/1.0",
            "Accept": "application/rss+xml, application/xml"
        }
    )

    try:
        with urllib.request.urlopen(
            request, timeout=20
        ) as response:
            xml_data = response.read()

        root = ET.fromstring(xml_data)

        articles = []

        for item in root.findall(".//item")[:8]:
            title = item.findtext("title", "").strip()
            link = item.findtext("link", "").strip()
            pub_date = item.findtext("pubDate", "").strip()

            source_element = item.find("source")

            source = (
                source_element.text.strip()
                if source_element is not None
                and source_element.text
                else "News source"
            )

            if pub_date:
                try:
                    date_obj = parsedate_to_datetime(pub_date)
                    pub_date = date_obj.strftime(
                        "%d %b %Y, %H:%M UTC"
                    )
                except Exception:
                    pass

            if title and link:
                articles.append({
                    "title": title,
                    "source": source,
                    "date": pub_date,
                    "url": link
                })

        if not articles:
            raise RuntimeError("No news articles found")

        return articles

    except Exception as error:
        logger.exception("News search failed")
        raise RuntimeError(
            "Live news search failed: " + str(error)
        ) from error


def make_news_context(articles):
    lines = []

    for index, article in enumerate(articles, 1):
        lines.append(
            str(index) + ". " + article["title"] +
            "\nSource: " + article["source"] +
            "\nDate: " + article["date"] +
            "\nLink: " + article["url"]
        )

    return "\n\n".join(lines)


# ---------------- GROQ ----------------

def ask_groq(message, language, news_context=None):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing")

    model = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b"
    )

    system_prompt = get_system_prompt(
        language, bool(news_context)
    )

    if news_context:
        message = (
            message +
            "\n\nLIVE NEWS SEARCH RESULTS:\n" +
            news_context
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
                    "content": system_prompt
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


# ---------------- GEMINI ----------------

def ask_gemini(message, language, news_context=None):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing")

    model = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

    model = model.removeprefix("models/")

    system_prompt = get_system_prompt(
        language, bool(news_context)
    )

    if news_context:
        message += (
            "\n\nLIVE NEWS SEARCH RESULTS:\n" +
            news_context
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
                    {"text": system_prompt}
                ]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": message}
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
            "Gemini returned no candidates: " +
            str(result.get("promptFeedback", {}))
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


# ---------------- CLAUDE ----------------

def ask_claude(message, language, news_context=None):
    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing")

    model = os.getenv(
        "CLAUDE_MODEL",
        "claude-sonnet-4-5"
    )

    system_prompt = get_system_prompt(
        language, bool(news_context)
    )

    if news_context:
        message += (
            "\n\nLIVE NEWS SEARCH RESULTS:\n" +
            news_context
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
            "system": system_prompt,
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


# ---------------- PROVIDERS ----------------

PROVIDERS = {
    "groq": ask_groq,
    "gemini": ask_gemini,
    "claude": ask_claude
}


# ---------------- HOME ----------------

@app.get("/")
def home():
    return {
        "status": "online",
        "name": "JARVIS AI",
        "mode": "automatic and manual",
        "news_search": "enabled",
        "providers": list(PROVIDERS.keys())
    }


# ---------------- HEALTH ----------------

@app.get("/health")
def health():
    return {"status": "healthy"}


# ---------------- PROVIDER STATUS ----------------

@app.get("/providers")
def providers():
    return {
        name: bool(os.getenv(env_name))
        for name, env_name in API_KEYS.items()
    }


# ---------------- CHAT ----------------

@app.post("/chat")
def chat(data: ChatRequest):
    message = data.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message is empty"
        )

    selected = (
        data.provider or "auto"
    ).strip().lower()

    # Search current news when requested.
    news_articles = None
    news_context = None

    if is_news_request(message):
        try:
            logger.info("Searching live news")

            news_articles = search_news(message)
            news_context = make_news_context(
                news_articles
            )

        except Exception as error:
            logger.exception("Live news unavailable")

            raise HTTPException(
                status_code=502,
                detail={
                    "message": "Live news search is unavailable",
                    "error": str(error)[:400]
                }
            )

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
                logger.info(
                    "Trying provider: %s", name
                )

                reply, model = PROVIDERS[name](
                    message,
                    data.language,
                    news_context
                )

                return {
                    "reply": reply,
                    "provider": name,
                    "model": model,
                    "news_mode": bool(news_articles),
                    "sources": news_articles or []
                }

            except Exception as error:
                logger.exception(
                    "Provider failed: %s", name
                )

                errors.append(
                    name + ": " + str(error)[:300]
                )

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
        reply, model = PROVIDERS[selected](
            message,
            data.language,
            news_context
        )

        return {
            "reply": reply,
            "provider": selected,
            "model": model,
            "news_mode": bool(news_articles),
            "sources": news_articles or []
        }

    except Exception as error:
        logger.exception(
            "Manual provider failed: %s", selected
        )

        raise HTTPException(
            status_code=502,
            detail={
                "message": selected + " AI service failed",
                "error": str(error)[:500]
            }
    )
    
