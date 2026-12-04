
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq

app = FastAPI(title="JARVIS AI API")

class ChatRequest(BaseModel):
    message: str
    language: str = "hi"

@app.get("/")
def home():
    return {"status": "online", "name": "JARVIS AI"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/chat")
def chat(data: ChatRequest):
    if not data.message.strip():
        raise HTTPException(400, "Message is empty")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(503, "AI key is not configured")

    try:
        client = Groq(api_key=api_key)

        language = (
            "Hindi" if data.language.lower().startswith("hi")
            else "English"
        )

        result = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are JARVIS, an intelligent personal AI "
                        "assistant. Reply naturally in "
                        + language +
                        ". Be helpful, clear and concise."
                    )
                },
                {"role": "user", "content": data.message}
            ],
            max_completion_tokens=800
        )

        return {"reply": result.choices[0].message.content}

    except Exception:
        raise HTTPException(502, "AI service temporarily unavailable")
        
