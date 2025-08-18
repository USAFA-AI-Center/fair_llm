# action/tools/builtin_tools/web_searcher.py

from core.interfaces.tools import AbstractTool

class WebSearcherTool(AbstractTool):
    """
    A tool that simulates searching the web for information.
    """
    name = "web_searcher"
    description = (
        "Searches the web for up-to-date information on a given topic. "
        "Use this to find current events, prices, facts, or other information not in your internal knowledge."
    )

    def use(self, query: str) -> str:
        """
        Simulates a web search. In a real implementation, this would
        make an API call to a search engine.

        This method should return only the raw result of the search, not
        any conversational prefixes like 'Observation:'.
        """
        print(f"--- SIMULATING WEB SEARCH FOR: '{query}' ---")
        query_lower = query.lower()

        if "weather" in query_lower:
            # Just return the factual information.
            return f"The weather in {query.split('in')[-1].strip()} is 75°F and sunny."
        
        if "bitcoin" in query_lower:
            # Just return the factual information.
            return "According to top search results, the current price of Bitcoin is $65,000 USD."
        
        # The tool should report what it found, or that it found nothing.
        return f"Web search for '{query}' did not yield a definitive answer. Try a more specific query."