import hashlib
import asyncio
import json
import threading
import requests
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any
from enum import Enum
import logging
from fairlib.core.prompts import DateContextMixin

from pydantic import BaseModel, Field
from fairlib.core.interfaces.tools import AbstractTool, SideEffect, TextResult, ToolOutput
from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.text_hygiene import log_safe


class WebSearchInput(BaseModel):
    """A web search query and its options."""
    query: str = Field(description="The search query.")
    search_type: str = Field(default="general", description="Type of search (general, news, academic, etc.).")
    extract_content: bool = Field(default=False, description="Whether to extract full page content.")

# Configure logging
logger = logging.getLogger(__name__)

# Default ceiling on the result string this tool returns as the agent's next
# observation. The body is third-party search content (titles, snippets,
# URLs) rendered into the prompt every turn, so an unbounded payload is a
# context-exhaustion vector. Overridable per tool via the "max_result_chars"
# config key. The invisible-character smuggling channel is closed separately,
# by json.dumps(ensure_ascii=True), which escapes control and non-ASCII
# characters to inert \\uXXXX text; the cap bounds the size.
_DEFAULT_MAX_RESULT_CHARS = 100_000


def _cap_result(result: str, max_chars: int) -> str:
    """Bound a returned observation string, marking any truncation."""
    if len(result) <= max_chars:
        return result
    marker = "\n... [result truncated]"
    return result[: max(0, max_chars - len(marker))] + marker


class SearchProvider(ABC):
    """Base class for search providers"""
    
    @abstractmethod
    def search(self, query: str, **kwargs) -> List[Dict[str, Any]]:
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        pass


class GooglePSEProvider(SearchProvider):
    """Google Programmable Search Engine provider using sync requests"""
    
    def __init__(self, api_key: str, search_engine_id: str):
        self.api_key = api_key
        self.search_engine_id = search_engine_id
        self.base_url = "https://www.googleapis.com/customsearch/v1"
        self.session = requests.Session()
        self._session_lock = threading.Lock()
        self.session.headers.update({'User-Agent': 'Mozilla/5.0 WebSearcherTool/1.0'})
        
    @property
    def name(self) -> str:
        return "Google PSE"
    
    def search(self, query: str, count: int = 10, **kwargs) -> List[Dict[str, Any]]:
        params = {
            "key": self.api_key,
            "cx": self.search_engine_id,
            "q": query,
            "num": min(count, 10),
            "safe": kwargs.get("safe_search", "active"),
        }
        
        # Add optional parameters
        if kwargs.get("date_restrict"):
            params["dateRestrict"] = kwargs["date_restrict"]
        if kwargs.get("site"):
            params["siteSearch"] = kwargs["site"]
            params["siteSearchFilter"] = "i"
            
        try:
            with self._session_lock:
                response = self.session.get(
                    self.base_url,
                    params=params,
                    timeout=10,
                )
            
            if response.status_code == 200:
                return self._parse_results(response.json(), query)
            elif response.status_code == 429:
                raise ToolInvocationError("Google PSE rate limit exceeded", tool_name="web_searcher")
            else:
                error_data = response.json()
                error_msg = error_data.get('error', {}).get('message', 'Unknown error')
                raise ToolInvocationError(f"Google PSE search failed: {error_msg}", tool_name="web_searcher")

        except requests.Timeout:
            raise ToolInvocationError("Google PSE search timed out", tool_name="web_searcher")
        except requests.RequestException as e:
            raise ToolInvocationError(f"Network error during Google PSE search: {str(e)}", tool_name="web_searcher")
    
    def _parse_results(self, data: Dict, query: str) -> List[Dict[str, Any]]:
        results = []
        search_info = data.get("searchInformation", {})
        total_results = search_info.get("totalResults", "0")
        
        for item in data.get("items", []):
            result = {
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "display_url": item.get("displayLink", ""),
                "snippet": item.get("snippet", ""),
                "source": "Google",
                "total_results": total_results,
                "original_query": query
            }
            
            # Extract metadata from pagemap if available
            if "pagemap" in item:
                pagemap = item["pagemap"]
                if "metatags" in pagemap and pagemap["metatags"]:
                    metatags = pagemap["metatags"][0]
                    result["date_published"] = (
                        metatags.get("article:published_time") or
                        metatags.get("published_time") or
                        metatags.get("publication_date")
                    )
                    result["author"] = metatags.get("author")
                    result["description"] = metatags.get("og:description")
            
            results.append(result)
        
        return results

class SearchCache:
    """Thread-safe in-memory cache for search results"""
    
    def __init__(self, ttl_seconds: int = 3600, max_size: int = 1000):
        self.cache = {}
        self.ttl = timedelta(seconds=ttl_seconds)
        self.max_size = max_size
        self._lock = threading.RLock()
    
    def get(self, query: str) -> Optional[List[Dict]]:
        with self._lock:
            key = self._get_cache_key(query)
            if key in self.cache:
                entry, timestamp = self.cache[key]
                if datetime.now() - timestamp < self.ttl:
                    logger.debug("Cache hit for query: %s", log_safe(query, max_chars=50))
                    return entry
                else:
                    del self.cache[key]
            return None
    
    def set(self, query: str, results: List[Dict]):
        with self._lock:
            key = self._get_cache_key(query)
            self.cache[key] = (results, datetime.now())
            
            # Implement LRU eviction if cache is too large
            if len(self.cache) > self.max_size:
                # Remove oldest entries
                sorted_items = sorted(self.cache.items(), key=lambda x: x[1][1])
                for old_key, _ in sorted_items[:100]:
                    del self.cache[old_key]
    
    def _get_cache_key(self, query: str) -> str:
        return hashlib.md5(query.encode()).hexdigest()


class SearchType(Enum):
    GENERAL = "general"
    NEWS = "news"
    ACADEMIC = "academic"
    CODE = "code"
    FINANCIAL = "financial"


class WebSearcherTool(AbstractTool):
    """
    A robust web searching tool that works reliably in any execution context.
    Uses synchronous HTTP requests to avoid event loop issues while maintaining
    high performance through connection pooling and caching.
    """
    
    name = "web_searcher"
    description = (
        "Searches the web for up-to-date information on a given topic."
    )
    input_schema = WebSearchInput
    output_schema = TextResult
    # Idempotent read against a search provider over the network.
    side_effect = SideEffect.EXTERNAL_READ
    reaches_network = True
    network_egress = (("www.googleapis.com", 443),)
    required_capability = "network"

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.cache = SearchCache(
            ttl_seconds=config.get("cache_ttl", 3600),
            max_size=config.get("cache_max_size", 1000)
        )
        self.max_results = config.get("max_results", 10)
        self.max_result_chars = config.get(
            "max_result_chars", _DEFAULT_MAX_RESULT_CHARS
        )
        self.providers = self._initialize_providers()
        self.date_context_mix = DateContextMixin()
        
    def _initialize_providers(self) -> List[SearchProvider]:
        """Initialize search providers based on configuration"""
        providers = []
        
        if "google_api_key" in self.config and "google_search_engine_id" in self.config:
            try:
                provider = GooglePSEProvider(
                    self.config["google_api_key"],
                    self.config["google_search_engine_id"]
                )
                providers.append(provider)
                logger.info("Initialized Google PSE provider")
            except Exception as e:
                logger.error(f"Failed to initialize Google PSE: {e}")
                
        if not providers:
            raise ConfigurationError("No search providers could be initialized")
            
        return providers
    
    async def acall(self, tool_input: WebSearchInput) -> ToolOutput:
        """Run a web search over the validated input and wrap the JSON results.

        Returns a TextResult carrying the JSON results string, the same
        observation the tool produced before the typed contract.
        """
        result = await asyncio.to_thread(
            self._search,
            tool_input.query,
            search_type=tool_input.search_type,
            extract_content=tool_input.extract_content,
        )
        # Bound the third-party search payload before it becomes the agent's
        # observation; invisible-character smuggling is already closed by the
        # ensure_ascii serialization in _search.
        return TextResult(result=_cap_result(result, self.max_result_chars))

    def _search(self, tool_input: str, search_type: str = "general", extract_content: bool = False) -> str:
        """
        Performs a web search with the given query.

        Args:
            tool_input: The search query
            search_type: Type of search (general, news, academic, etc.)
            extract_content: Whether to extract full content (not implemented in sync version)

        Returns:
            JSON string with search results
        """
        try:
            # First, add context to current date/time
            tool_input = self.date_context_mix.enhance_with_date(tool_input)

            # Check cache first
            cached = self.cache.get(tool_input)
            if cached:
                return json.dumps({
                    "results": cached, 
                    "from_cache": True,
                    "timestamp": datetime.now().isoformat()
                }, indent=2)
            
            # Enhance query based on type and content
            enhanced_query = self._enhance_query(tool_input, search_type)
            # The query is the model's own tool-call argument (an injection
            # payload from a retrieved document can steer it), so it is
            # log_safe'd before the log sink: a bare slice bounds length but
            # leaves an embedded newline that would forge a spoofed record.
            logger.info("Searching for: %s", log_safe(enhanced_query, max_chars=100))
            
            # Try each provider until one succeeds
            results = None
            errors = []
            
            for provider in self.providers:
                try:
                    logger.info(f"Trying provider: {provider.name}")
                    results = provider.search(enhanced_query, count=self.max_results)
                    
                    if results:
                        logger.info(f"Got {len(results)} results from {provider.name}")
                        break
                        
                except Exception as e:
                    # str(e) can quote the provider's remote error body,
                    # which reflects the model-supplied query, so the log
                    # copy is log_safe'd to keep an embedded newline from
                    # forging a spoofed record. The unsanitized error_msg
                    # still goes into the errors list, which is returned as
                    # JSON (json.dumps escapes newlines) and stays faithful.
                    error_msg = f"{provider.name}: {str(e)}"
                    logger.warning("%s", log_safe(error_msg))
                    errors.append(error_msg)
                    continue

            if not results:
                logger.error("All providers failed. Errors: %s", log_safe(str(errors)))
                return json.dumps({
                    "error": "All search providers failed",
                    "details": errors,
                    "query": tool_input
                }, indent=2)
            
            # Rank and process results
            ranked_results = self._rank_results(results, tool_input)
            
            # Cache successful results
            self.cache.set(tool_input, ranked_results)
            
            # ensure_ascii is load-bearing here, not cosmetic: the results
            # carry untrusted third-party text, and escaping every control
            # and non-ASCII character to inert \\uXXXX is what keeps an
            # invisible or newline character in a snippet from smuggling a
            # hidden payload or a forged line into the observation.
            return json.dumps({
                "query": tool_input,
                "enhanced_query": enhanced_query,
                "search_type": search_type,
                "results": ranked_results,
                "timestamp": datetime.now().isoformat()
            }, indent=2, ensure_ascii=True)
            
        except Exception as e:
            logger.error("Unexpected error in search: %s", log_safe(str(e)), exc_info=True)
            return json.dumps({
                "error": "Search failed",
                "details": str(e),
                "query": tool_input
            }, indent=2)
    
    def _enhance_query(self, query: str, search_type: str) -> str:
        """Enhance query based on search type and content analysis"""
        
        # Base enhancements by search type
        enhancements = {
            SearchType.NEWS.value: f"{query} news {datetime.now().year}",
            SearchType.ACADEMIC.value: f"{query} research paper scholarly",
            SearchType.CODE.value: f"{query} programming code example",
            SearchType.FINANCIAL.value: f"{query} finance market data"
        }
        
        enhanced = enhancements.get(search_type, query)
        
        # Additional enhancements for specific topics
        query_lower = query.lower()
        
        # Time-based queries
        if "past" in query_lower or "last" in query_lower:
            import re
            years_match = re.search(r'(\d+)\s*years?', query_lower)
            if years_match:
                years = int(years_match.group(1))
                enhanced += f" {datetime.now().year - years}-{datetime.now().year}"
        
        return enhanced
    
    def _rank_results(self, results: List[Dict], original_query: str) -> List[Dict]:
        """Rank results based on relevance, authority, and freshness"""
        query_terms = set(original_query.lower().split())
        
        for result in results:
            score = 0

            # Text relevance scoring
            text = (result.get("title", "") + " " + result.get("snippet", "")).lower()
            
            # Term frequency
            for term in query_terms:
                score += text.count(term) * 2
            
            # Exact phrase match bonus
            if original_query.lower() in text:
                score += 20
            
            # URL/domain quality scoring
            url = result.get("url", "").lower()
            trusted_domains = {
                "nasa.gov": 20,
                "noaa.gov": 20,
                "climate.gov": 18,
                "nature.com": 15,
                "science.org": 15,
                "arxiv.org": 12,
                "github.com": 10,
                "stackoverflow.com": 8,
                ".org": 4
            }
            
            for domain, bonus in trusted_domains.items():
                if domain in url:
                    score += bonus
                    break
            
            # Data source indicators
            if any(indicator in text for indicator in ["download", "csv", "api", "dataset"]):
                score += 10
            
            result["relevance_score"] = score
        
        # Sort by relevance score
        return sorted(results, key=lambda x: x.get("relevance_score", 0), reverse=True)