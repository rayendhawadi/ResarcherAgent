from typing import TypedDict, List, Optional


class SearchResult(TypedDict):
    query: str
    url: str
    title: str
    content: str
    score: float


class VerificationResult(TypedDict):
    is_sufficient: bool
    missing_info: List[str]
    feedback: str


class AgentState(TypedDict):
    query: str                              # question originale de l'utilisateur
    sub_queries: List[str]                  # sous-questions générées par le planner
    search_results: List[SearchResult]      # résultats bruts / nettoyés de Tavily
    draft_answer: str                       # brouillon de synthèse
    verification: Optional[VerificationResult]
    loop_count: int                         # nombre de boucles de vérification effectuées
    final_report: str                       # sortie finale
    sources: List[str]                      # URLs citées