"""12 · llm — connect to the model.

One place, one model: get_llm() returns a LangChain chat model that calls
Gemini (config.LLM_MODEL_NAME). Supports Vertex AI if PROJECT_ID is used,
or Google AI Studio via GEMINI_API_KEY.
"""

import os
from langchain_google_genai import ChatGoogleGenerativeAI

from hr_assistant import config


def get_llm():
    """The app's chat model — Gemini, temperature 0."""
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return ChatGoogleGenerativeAI(
            model=config.LLM_MODEL_NAME,
            google_api_key=api_key,
            vertexai=False,
            temperature=0,
        )
    return ChatGoogleGenerativeAI(
        model=config.LLM_MODEL_NAME,
        vertexai=True,
        project=config.PROJECT_ID,
        location=config.LOCATION,
        temperature=0,
    )
