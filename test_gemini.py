"""Minimal Gemini model-selection diagnostic."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from google import genai
from config import get_settings


load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
model = get_settings().gemini_model
print(f"Model attempted: {model}")
client.models.generate_content(model=model, contents="Reply with exactly OK.")
print("Result: PASS")
