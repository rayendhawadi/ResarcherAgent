from langgraph.graph import StateGraph, END

import config
from state import AgentState
from nodes import (
    plan_node,
    search_node,
    extract_node,
    synthesize_node,
    verify_node,
    finalize_node,
)


def should_loop(state: AgentState) -> str:
    """Décide si on reboucle vers la recherche ou si on finalise le rapport."""
    verification = state["verification"]
    if verification["is_sufficient"]:
        return "finalize"
    if state["loop_count"] >= config.MAX_VERIFICATION_LOOPS:
        # Garde-fou : on évite une boucle infinie même si la vérification échoue toujours
        return "finalize"
    return "search"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("plan", plan_node)
    graph.add_node("search", search_node)
    graph.add_node("extract", extract_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("verify", verify_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "search")
    graph.add_edge("search", "extract")
    graph.add_edge("extract", "synthesize")
    graph.add_edge("synthesize", "verify")

    graph.add_conditional_edges(
        "verify",
        should_loop,
        {"search": "search", "finalize": "finalize"},
    )

    graph.add_edge("finalize", END)

    return graph.compile()