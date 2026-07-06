from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

import config


def get_fast_llm(temperature: float = 0.0) -> ChatGroq:
    """Llama 3.3 70B via Groq : rapide et peu coûteux.
    Utilisé pour le planning et la vérification (tâches structurées, JSON strict)."""
    return ChatGroq(
        model=config.GROQ_MODEL,
        api_key=config.GROQ_API_KEY,
        temperature=temperature,
    )


def get_reasoning_llm(temperature: float = 0.3) -> ChatOpenAI:
    """GPT-OSS-120B via Cerebras (endpoint compatible OpenAI).
    Utilisé pour la synthèse finale, qui demande plus de nuance et de raisonnement."""
    return ChatOpenAI(
        model=config.CEREBRAS_MODEL,
        api_key=config.CEREBRAS_API_KEY,
        base_url=config.CEREBRAS_BASE_URL,
        temperature=temperature,
    )