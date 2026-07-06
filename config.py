import os
from dotenv import load_dotenv

load_dotenv()

# --- Clés API ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# --- Modèles ---
GROQ_MODEL = "llama-3.3-70b-versatile"   # rapide -> planning + vérification
CEREBRAS_MODEL = "gpt-oss-120b"          # raisonnement poussé -> synthèse finale
CEREBRAS_BASE_URL = "https://api.cerebras.ai/v1"

# --- Paramètres de l'agent ---
MAX_SUBQUERIES = 4
MAX_SEARCH_RESULTS_PER_QUERY = 5
MAX_VERIFICATION_LOOPS = 2

# --- Validation au démarrage ---
missing = [
    name for name, val in [
        ("GROQ_API_KEY", GROQ_API_KEY),
        ("CEREBRAS_API_KEY", CEREBRAS_API_KEY),
        ("TAVILY_API_KEY", TAVILY_API_KEY),
    ] if not val
]
if missing:
    raise EnvironmentError(
        f"Clé(s) manquante(s) dans .env : {', '.join(missing)}"
    )