# action/tools/builtin_tools/web_searcher.py

from modules.action.tools.base import AbstractTool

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
        """
        print(f"--- SIMULATING WEB SEARCH FOR: '{query}' ---")
        if "weather" in query.lower():
            return f"Observation: The weather in {query.split('in')[-1].strip()} is 75°F and sunny."
        if "bitcoin" in query.lower():
            return "Observation: According to top search results, the current price of Bitcoin is $65,000 USD."
        
        return f"Observation: Web search for '{query}' did not yield a definitive answer. Try a more specific query."
