import json
from typing import List

from langchain_core.messages import SystemMessage, HumanMessage

import config
from models import get_fast_llm, get_reasoning_llm
from tools import get_search_tool
from state import AgentState, SearchResult

search_tool = get_search_tool()


# ---------- 1. Planning : décomposition de la requête ----------
PLAN_SYSTEM_PROMPT = """Tu es un assistant de recherche. Décompose la question de l'utilisateur
en 2 à {max_q} sous-questions précises et complémentaires qui permettront de couvrir le sujet.
Réponds UNIQUEMENT en JSON strict, sans aucun texte autour, format :
{{"sub_queries": ["...", "..."]}}"""


def plan_node(state: AgentState) -> AgentState:
    llm = get_fast_llm()
    messages = [
        SystemMessage(content=PLAN_SYSTEM_PROMPT.format(max_q=config.MAX_SUBQUERIES)),
        HumanMessage(content=state["query"]),
    ]
    response = llm.invoke(messages)

    try:
        parsed = json.loads(response.content)
        sub_queries = parsed["sub_queries"][: config.MAX_SUBQUERIES]
    except (json.JSONDecodeError, KeyError, TypeError):
        # Fallback : si le parsing JSON échoue, on repart sur la requête brute
        sub_queries = [state["query"]]

    return {**state, "sub_queries": sub_queries}


# ---------- 2. Recherche web (Tavily) ----------
def search_node(state: AgentState) -> AgentState:
    all_results: List[SearchResult] = list(state.get("search_results", []))

    # Premier passage : les sous-questions du planner.
    # Passages suivants (après une vérification négative) : les infos manquantes.
    if state["loop_count"] == 0:
        queries = state["sub_queries"]
    else:
        queries = state["verification"]["missing_info"] or [state["query"]]

    for q in queries:
        try:
            raw_results = search_tool.invoke({"query": q})
        except Exception as e:
            # On ne bloque pas tout le pipeline si une recherche échoue
            print(f"[search_node] Erreur de recherche pour '{q}': {e}")
            continue

        for r in raw_results:
            all_results.append({
                "query": q,
                "url": r.get("url", ""),
                "title": r.get("title", r.get("url", "")),
                "content": r.get("content", ""),
                "score": r.get("score", 0.0),
            })

    return {**state, "search_results": all_results}


# ---------- 3. Extraction / nettoyage ----------
def extract_node(state: AgentState) -> AgentState:
    """Tavily renvoie déjà du contenu nettoyé. Ici on déduplique par URL
    et on retire les extraits trop courts pour être exploitables."""
    seen_urls = set()
    cleaned = []
    for r in state["search_results"]:
        if not r["url"] or r["url"] in seen_urls:
            continue
        if len(r["content"].strip()) < 50:
            continue
        seen_urls.add(r["url"])
        cleaned.append(r)

    return {**state, "search_results": cleaned}


# ---------- 4. Synthèse (LLM de raisonnement) ----------
SYNTH_SYSTEM_PROMPT = """Tu es un rédacteur de rapports de recherche rigoureux.
À partir des extraits fournis, rédige une réponse claire et structurée à la question de l'utilisateur.

Règles strictes :
- Base-toi UNIQUEMENT sur les extraits fournis, n'invente jamais d'information.
- Cite la source de chaque affirmation importante avec [n], en référence au numéro de l'extrait.
- Si les extraits ne permettent pas de répondre complètement, dis-le explicitement plutôt que de deviner.
- Structure ta réponse avec des sections claires si le sujet le justifie."""


def synthesize_node(state: AgentState) -> AgentState:
    llm = get_reasoning_llm()

    sources_block = "\n\n".join(
        f"[{i + 1}] {r['title']} ({r['url']})\n{r['content'][:1500]}"
        for i, r in enumerate(state["search_results"])
    )

    messages = [
        SystemMessage(content=SYNTH_SYSTEM_PROMPT),
        HumanMessage(
            content=f"Question : {state['query']}\n\nExtraits disponibles :\n{sources_block}"
        ),
    ]
    response = llm.invoke(messages)

    sources = [r["url"] for r in state["search_results"]]
    return {**state, "draft_answer": response.content, "sources": sources}


# ---------- 5. Vérification (critique du brouillon) ----------
VERIFY_SYSTEM_PROMPT = """Tu es un relecteur critique et exigeant. Évalue si le brouillon de réponse
répond complètement et précisément à la question, en te basant uniquement sur les sources listées.
Réponds UNIQUEMENT en JSON strict, sans aucun texte autour, format :
{{"is_sufficient": true/false, "missing_info": ["sous-question 1", "..."], "feedback": "..."}}
Si is_sufficient est true, missing_info doit être une liste vide."""


def verify_node(state: AgentState) -> AgentState:
    llm = get_fast_llm()
    messages = [
        SystemMessage(content=VERIFY_SYSTEM_PROMPT),
        HumanMessage(
            content=f"Question : {state['query']}\n\nBrouillon :\n{state['draft_answer']}"
        ),
    ]
    response = llm.invoke(messages)

    try:
        verification = json.loads(response.content)
    except json.JSONDecodeError:
        verification = {
            "is_sufficient": True,
            "missing_info": [],
            "feedback": "Parsing JSON échoué, le brouillon est accepté par défaut.",
        }

    return {
        **state,
        "verification": verification,
        "loop_count": state["loop_count"] + 1,
    }


# ---------- 6. Sortie finale ----------
def finalize_node(state: AgentState) -> AgentState:
    sources_list = "\n".join(f"[{i + 1}] {url}" for i, url in enumerate(state["sources"]))
    report = f"{state['draft_answer']}\n\n---\nSources :\n{sources_list}"
    return {**state, "final_report": report}