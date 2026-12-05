
import os
import json
import logging
import urllib.request
import urllib.error
import urllib.parse
import xml.etree.ElementTree as ET

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# ---------------- LOGGING ----------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("JARVIS")

app = FastAPI(title="JARVIS AI API", version="2.0.0")


# ---------------- REQUEST MODEL ----------------

class ChatRequest(BaseModel):
    message: str
    language: str = "hi"
    provider: str = "auto"


# ---------------- PROVIDER SETTINGS ----------------

PROVIDER_ORDER = ["groq", "gemini", "claude"]

PROVIDERS = {
    "groq": {
        "key": "GROQ_API_KEY",
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    },
    "gemini": {
        "key": "GEMINI_API_KEY",
        "model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    },
    "claude": {
        "key": "ANTHROPIC_API_KEY",
        "model": os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")
    }
}


# ---------------- BASIC HELPERS ----------------

def current_time():
    return datetime.now(timezone.utc)


def current_time_text():
    return current_time().strftime("%d %B %Y, %H:%M UTC")


def get_api_key(provider):
    return os.getenv(PROVIDERS[provider]["key"], "").strip()


def post_json(url, payload, headers=None):
    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            **(headers or {})
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            return json.loads(response.read().decode("utf-8"))

    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        logger.error("API HTTP error %s: %s", error.code, details[:1000])
        raise Exception(f"HTTP {error.code}: {details[:500]}")

    except Exception as error:
        logger.exception("Request failed")
        raise Exception(str(error))


# ---------------- NEWS DETECTION ----------------

def is_news_request(message):
    text = message.lower()

    keywords = [
        "news", "latest news", "breaking news",
        "today news", "headlines",
        "khabar", "khabrein", "samachar",
        "taaza khabar", "aaj ki khabar",
        "aaj ka samachar", "taza samachar",
        "bihar news", "india news",
        "world news", "live news"
    ]

    return any(word in text for word in keywords)


def get_news_categories(message):
    text = message.lower()

    all_words = [
        "all news", "sabhi news", "sabhi khabar",
        "teenon", "teeno", "bihar india world",
        "bihar, india", "india, world",
        "world, india", "sab jagah"
    ]

    if any(word in text for word in all_words):
        return ["Bihar", "India", "World"]

    categories = []

    bihar_words = ["bihar", "patna", "बिहार", "पटना"]
    india_words = ["india", "indian", "bharat", "भारत", "देश"]
    world_words = ["world", "international", "global", "duniya", "विश्व", "दुनिया"]

    if any(word in text for word in bihar_words):
        categories.append("Bihar")

    if any(word in text for word in india_words):
        categories.append("India")

    if any(word in text for word in world_words):
        categories.append("World")

    if not categories:
        categories = ["India"]

    return categories


# ---------------- NEWS SEARCH ----------------

def parse_news_date(date_string):
    try:
        parsed = parsedate_to_datetime(date_string)

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    except Exception:
        return None


def search_one_category(category):
    now = current_time()
    cutoff = now - timedelta(hours=24)

    queries = {
        "Bihar": "Bihar when:1d",
        "India": "India when:1d",
        "World": "World international when:1d"
    }

    query = urllib.parse.quote(queries[category])

    url = (
        "https://news.google.com/rss/search?q="
        + query
        + "&hl=hi-IN&gl=IN&ceid=IN:hi"
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 JARVIS-News/2.0"
        }
    )

    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            xml_data = response.read()

        root = ET.fromstring(xml_data)
        articles = []

        for item in root.findall(".//item"):
            title = item.findtext("title", "").strip()
            link = item.findtext("link", "").strip()
            pub_date = item.findtext("pubDate", "").strip()

            source_element = item.find("source")
            source = (
                source_element.text.strip()
                if source_element is not None and source_element.text
                else "Unknown source"
            )

            published = parse_news_date(pub_date)

            # Date unavailable: reject the article.
            if not published:
                continue

            # Reject old articles and future dates.
            if published < cutoff or published > now:
                continue

            if not title or not link:
                continue

            articles.append({
                "category": category,
                "title": title,
                "source": source,
                "date": published.strftime("%d %b %Y, %H:%M UTC"),
                "published_utc": published.isoformat(),
                "url": link
            })

        # Newest articles first.
        articles.sort(
            key=lambda article: article["published_utc"],
            reverse=True
        )

        return articles[:8]

    except Exception as error:
        logger.error("%s news search failed: %s", category, error)
        return []


def search_news(message):
    categories = get_news_categories(message)
    all_articles = []

    for category in categories:
        articles = search_one_category(category)
        all_articles.extend(articles)

    all_articles.sort(
        key=lambda article: article["published_utc"],
        reverse=True
    )

    return all_articles


# ---------------- NEWS CONTEXT ----------------

def make_news_context(articles):
    now_text = current_time_text()

    if not articles:
        return (
            "LIVE NEWS SEARCH RESULT: No verified-date news articles "
            "were found within the last 24 hours. Do not invent news. "
            "Do not use old articles as today's news. Tell the user "
            "that no fresh news was found."
        )

    lines = [
        "LIVE NEWS SEARCH RESULTS",
        f"Current server time: {now_text}",
        "All articles below passed the last-24-hours date filter.",
        "Use only these articles. Do not invent headlines or dates.",
        ""
    ]

    for index, article in enumerate(articles, start=1):
        lines.extend([
            f"{index}. Category: {article['category']}",
            f"Headline: {article['title']}",
            f"Source: {article['source']}",
            f"Published: {article['date']}",
            f"Link: {article['url']}",
            ""
        ])

    return "\n".join(lines)


# ---------------- SYSTEM PROMPT ----------------

def get_system_prompt(language, news_mode=False):
    language_instruction = (
        "Reply in Hindi. Use simple natural Hindi."
        if language.lower().startswith("hi")
        else "Reply in English."
    )

    prompt = f"""
You are JARVIS, a helpful personal AI assistant.

Current actual server time: {current_time_text()}

Important identity rules:
- Address the user as Boss naturally.
- If asked the user's name, answer: ML AMIT.
- Never claim that you performed a phone action unless it was actually performed.
- Give clear, useful and honest answers.
- Never invent facts, dates, sources or links.

Language:
{language_instruction}
"""

    if news_mode:
        prompt += """
NEWS RULES:
- Use only the LIVE NEWS SEARCH RESULTS supplied in this request.
- These articles have been filtered to the previous 24 hours.
- Mention the article's actual published date and source.
- Separate Bihar, India and World news when those categories are present.
- Never describe an old or missing article as today's news.
- Never invent breaking news.
- If no articles are supplied, clearly say that no verified fresh news
  was found in the last 24 hours.
- Do not guess today's date. Use the current server time above.
- Keep the news summary concise and easy to understand.
"""

    return prompt


# ---------------- GROQ ----------------

def ask_groq(message, language, news_context=None):
    api_key = get_api_key("groq")

    if not api_key:
        raise Exception("GROQ_API_KEY is not configured")

    system_prompt = get_system_prompt(
        language,
        news_mode=news_context is not None
    )

    if news_context:
        system_prompt += "\n\n" + news_context

    model = PROVIDERS["groq"]["model"]

    result = post_json(
        "https://api.groq.com/openai/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message}
            ],
            "temperature": 0.3,
            "max_tokens": 1800
        },
        {
            "Authorization": f"Bearer {api_key}"
        }
    )

    reply = result["choices"][0]["message"]["content"]

    return reply, model


# ---------------- GEMINI ----------------

def ask_gemini(message, language, news_context=None):
    api_key = get_api_key("gemini")

    if not api_key:
        raise Exception("GEMINI_API_KEY is not configured")

    model = PROVIDERS["gemini"]["model"]

    system_prompt = get_system_prompt(
        language,
        news_mode=news_context is not None
    )

    if news_context:
        system_prompt += "\n\n" + news_context

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={urllib.parse.quote(api_key)}"
    )

    full_message = system_prompt + "\n\nUSER MESSAGE:\n" + message

    result = post_json(
        url,
        {
            "contents": [
                {
                    "parts": [
                        {"text": full_message}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": 1800
            }
        }
    )

    reply = (
        result["candidates"][0]["content"]["parts"][0]["text"]
    )

    return reply, model


# ---------------- CLAUDE ----------------

def ask_claude(message, language, news_context=None):
    api_key = get_api_key("claude")

    if not api_key:
        raise Exception("ANTHROPIC_API_KEY is not configured")

    model = PROVIDERS["claude"]["model"]

    system_prompt = get_system_prompt(
        language,
        news_mode=news_context is not None
    )

    if news_context:
        system_prompt += "\n\n" + news_context

    result = post_json(
        "https://api.anthropic.com/v1/messages",
        {
            "model": model,
            "max_tokens": 1800,
            "system": system_prompt,
            "messages": [
                {
                    "role": "user",
                    "content": message
                }
            ]
        },
        {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01"
        }
    )

    reply = "".join(
        block.get("text", "")
        for block in result.get("content", [])
        if block.get("type") == "text"
    )

    return reply, model


# ---------------- PROVIDER DISPATCH ----------------

def ask_provider(provider, message, language, news_context=None):
    if provider == "groq":
        return ask_groq(message, language, news_context)

    if provider == "gemini":
        return ask_gemini(message, language, news_context)

    if provider == "claude":
        return ask_claude(message, language, news_context)

    raise Exception("Unknown provider")


# ---------------- API ROUTES ----------------

@app.get("/")
def home():
    return {
        "name": "JARVIS AI API",
        "version": "2.0.0",
        "status": "online"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "time": current_time_text()
    }


@app.get("/providers")
def providers():
    return {
        name: {
            "available": bool(get_api_key(name)),
            "model": config["model"]
        }
        for name, config in PROVIDERS.items()
    }


@app.post("/chat")
def chat(request: ChatRequest):
    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    selected_provider = request.provider.lower().strip()

    if selected_provider != "auto" and selected_provider not in PROVIDER_ORDER:
        raise HTTPException(
            status_code=400,
            detail="Invalid provider. Use auto, groq, gemini or claude."
        )

    # Search news once, then share the same results with every provider.
    news_mode = is_news_request(message)
    articles = []
    news_context = None

    if news_mode:
        articles = search_news(message)
        news_context = make_news_context(articles)

    if selected_provider == "auto":
        provider_order = PROVIDER_ORDER
    else:
        provider_order = [selected_provider]

    errors = []

    for provider in provider_order:
        if not get_api_key(provider):
            errors.append(f"{provider}: API key not configured")
            continue

        try:
            reply, model = ask_provider(
                provider,
                message,
                request.language,
                news_context
            )

            return {
                "reply": reply,
                "provider": provider,
                "model": model,
                "news_mode": news_mode,
                "news_window": "last_24_hours" if news_mode else None,
                "news_count": len(articles),
                "sources": articles
            }

        except Exception as error:
            logger.error("%s failed: %s", provider, error)
            errors.append(f"{provider}: {str(error)}")

    raise HTTPException(
        status_code=502,
        detail={
            "message": "All selected AI providers failed.",
            "errors": errors
        }
)
    
