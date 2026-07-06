from langchain_community.tools.tavily_search import TavilySearchResults

import config


def get_search_tool() -> TavilySearchResults:
    return TavilySearchResults(
        max_results=config.MAX_SEARCH_RESULTS_PER_QUERY,
        api_key=config.TAVILY_API_KEY,
        include_answer=False,
        include_raw_content=True,
    )