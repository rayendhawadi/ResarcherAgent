from graph import build_graph


def run_research_agent(query: str) -> str:
    agent = build_graph()

    initial_state = {
        "query": query,
        "sub_queries": [],
        "search_results": [],
        "draft_answer": "",
        "verification": None,
        "loop_count": 0,
        "final_report": "",
        "sources": [],
    }

    result = agent.invoke(initial_state)
    return result["final_report"]


if __name__ == "__main__":
    question = input("Question de recherche : ")
    print("\nRecherche en cours...\n")
    report = run_research_agent(question)
    print(report)