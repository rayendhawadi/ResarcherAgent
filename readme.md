# Agent de recherche automatisée

Agent construit avec LangGraph, qui décompose une question, recherche sur le web via Tavily,
synthétise une réponse sourcée, et se vérifie lui-même avant de rendre son rapport final.

## Architecture

```
plan -> search -> extract -> synthesize -> verify -> (search si incomplet) -> finalize
```

- **plan** : décompose la question en sous-questions (Llama 3.3 70B via Groq)
- **search** : interroge Tavily pour chaque sous-question
- **extract** : déduplique et nettoie les résultats
- **synthesize** : rédige une réponse sourcée (GPT-OSS-120B via Cerebras)
- **verify** : vérifie que la réponse est complète (Llama 3.3 70B via Groq), reboucle sur
  `search` si des informations manquent (max `MAX_VERIFICATION_LOOPS` fois)
- **finalize** : assemble le rapport final avec la liste des sources

## Installation

```bash
pip install -r requirements.txt
cp .env.example .env
# Remplir .env avec tes clés API (Groq, Cerebras, Tavily)
```

## Utilisation

```bash
python main.py
```

## Configuration

Tous les paramètres ajustables (modèles, nombre de sous-questions, nombre de résultats
par recherche, nombre max de boucles de vérification) sont centralisés dans `config.py`.

## Pistes d'amélioration pour la production

- Ajouter LangSmith pour tracer les appels, coûts et latences
- Ajouter un retry/backoff sur les appels Groq/Cerebras/Tavily (rate limits)
- Remplacer le parsing JSON manuel par le structured output natif des modèles
- Ajouter un jeu de test + scoring pour évaluer la qualité des réponses dans le temps