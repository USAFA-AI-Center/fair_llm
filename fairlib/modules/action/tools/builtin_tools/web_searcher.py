import asyncio
import hashlib
import json
import threading
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests
from pydantic import BaseModel, Field

from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    EgressPolicyDeniedError,
    NetworkEgressDeniedError,
    ToolInvocationError,
)
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.log import get_logger
from fairlib.core.prompts import DateContextMixin
from fairlib.core.security_context import current_security_manager


def _peer_ip_from_response(response: Any) -> Optional[str]:
    """Return the connected peer IP from a requests response, if available."""
    raw = getattr(response, "raw", None)
    conn = getattr(raw, "connection", None) if raw is not None else None
    sock = getattr(conn, "sock", None) if conn is not None else None
    if sock is None and conn is not None:
        sock = getattr(conn, "socket", None)
    if sock is None:
        return None
    try:
        peer = sock.getpeername()
    except OSError:
        return None
    if not peer:
        return None
    return peer[0]


class WebSearchInput(BaseModel):
    """A web search query and its options."""

    query: str = Field(description="The search query.")
    search_type: str = Field(
        default="general", description="Type of search (general, news, academic, etc.)."
    )
    extract_content: bool = Field(
        default=False, description="Whether to extract full page content."
    )


# Configure logging
logger = get_logger(__name__)


class SearchProvider(ABC):
    """Interface for a search backend."""

    @abstractmethod
    def search(self, query: str, **kwargs) -> List[Dict[str, Any]]:
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass


class GooglePSEProvider(SearchProvider):
    """Google Programmable Search Engine backend over synchronous requests."""

    def __init__(self, api_key: str, search_engine_id: str):
        self.api_key = api_key
        self.search_engine_id = search_engine_id
        self.base_url = "https://www.googleapis.com/customsearch/v1"
        self.session = requests.Session()
        self._session_lock = threading.Lock()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 WebSearcherTool/1.0"})

    @property
    def name(self) -> str:
        return "Google PSE"

    def _validate_egress(self, url: str) -> None:
        """Construct-time host allow + connect-time peer recheck helpers."""
        security = current_security_manager()
        if security is None:
            raise ConfigurationError(
                "GooglePSEProvider refuses to search without a bound security "
                "manager; bind one via ToolExecutor / security context."
            )
        parsed = urlparse(url)
        host = parsed.hostname
        port = parsed.port or (443 if (parsed.scheme or "").lower() == "https" else 80)
        if not host:
            raise NetworkEgressDeniedError(
                f"Network search refuses hostless URL ({url!r}).",
                host="",
                port=port,
                tool_name="web_searcher",
            )
        try:
            security.validate_network_egress(host, port)
        except CapabilityDeniedError as exc:
            raise NetworkEgressDeniedError(
                str(exc),
                host=host,
                port=port,
                tool_name="web_searcher",
            ) from exc
        except EgressPolicyDeniedError as exc:
            raise NetworkEgressDeniedError(
                str(exc),
                host=exc.host,
                port=exc.port,
                tool_name="web_searcher",
            ) from exc

    def _recheck_peer(self, response: Any, *, host: str, port: int) -> None:
        security = current_security_manager()
        if security is None:
            raise ConfigurationError(
                "GooglePSEProvider refuses peer recheck without a security manager."
            )
        peer_ip = _peer_ip_from_response(response)
        if peer_ip is None:
            response.close()
            raise NetworkEgressDeniedError(
                f"Network egress to {host}:{port} could not be verified "
                "(no peer address after connect).",
                host=host,
                port=port,
                tool_name="web_searcher",
            )
        validate_peer = getattr(security, "validate_connected_peer", None)
        try:
            if callable(validate_peer):
                validate_peer(peer_ip, port)
            else:
                from fairlib.core.interfaces.security import AbstractSecurityManager

                AbstractSecurityManager.validate_connected_peer(
                    security, peer_ip, port
                )
        except (CapabilityDeniedError, EgressPolicyDeniedError) as exc:
            response.close()
            raise NetworkEgressDeniedError(
                str(exc),
                host=peer_ip,
                port=port,
                tool_name="web_searcher",
            ) from exc

    def search(self, query: str, count: int = 10, **kwargs) -> List[Dict[str, Any]]:
        params = {
            "key": self.api_key,
            "cx": self.search_engine_id,
            "q": query,
            "num": min(count, 10),
            "safe": kwargs.get("safe_search", "active"),
        }

        if kwargs.get("date_restrict"):
            params["dateRestrict"] = kwargs["date_restrict"]
        if kwargs.get("site"):
            params["siteSearch"] = kwargs["site"]
            params["siteSearchFilter"] = "i"

        self._validate_egress(self.base_url)
        parsed = urlparse(self.base_url)
        host = parsed.hostname or ""
        port = parsed.port or 443
        try:
            with self._session_lock:
                response = self.session.get(
                    self.base_url,
                    params=params,
                    timeout=10,
                    allow_redirects=False,
                )
            try:
                self._recheck_peer(response, host=host, port=port)
                if 300 <= response.status_code < 400:
                    raise ToolInvocationError(
                        f"Redirect response ({response.status_code}) from "
                        f"{self.base_url}; redirects are disabled for egress safety.",
                        tool_name="web_searcher",
                        kind=ToolInvocationError.Kind.EGRESS_DENIED,
                        retryable=False,
                    )

                if response.status_code == 200:
                    return self._parse_results(response.json(), query)
                elif response.status_code == 429:
                    raise ToolInvocationError(
                        "Google PSE rate limit exceeded", tool_name="web_searcher"
                    )
                else:
                    error_data = response.json()
                    error_msg = error_data.get("error", {}).get(
                        "message", "Unknown error"
                    )
                    raise ToolInvocationError(
                        f"Google PSE search failed: {error_msg}",
                        tool_name="web_searcher",
                    )
            finally:
                response.close()

        except (NetworkEgressDeniedError, ToolInvocationError, ConfigurationError):
            raise
        except requests.Timeout:
            raise ToolInvocationError(
                "Google PSE search timed out", tool_name="web_searcher"
            )
        except requests.RequestException as e:
            raise ToolInvocationError(
                f"Network error during Google PSE search: {str(e)}",
                tool_name="web_searcher",
            )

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
                "original_query": query,
            }

            # Publication metadata lives in the pagemap when the page exposes it.
            if "pagemap" in item:
                pagemap = item["pagemap"]
                if "metatags" in pagemap and pagemap["metatags"]:
                    metatags = pagemap["metatags"][0]
                    result["date_published"] = (
                        metatags.get("article:published_time")
                        or metatags.get("published_time")
                        or metatags.get("publication_date")
                    )
                    result["author"] = metatags.get("author")
                    result["description"] = metatags.get("og:description")

            results.append(result)

        return results


class SearchCache:
    """Thread-safe in-memory cache of search results with a TTL."""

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
                    logger.debug("Cache hit for query: %s", query)
                    return entry
                else:
                    del self.cache[key]
            return None

    def set(self, query: str, results: List[Dict]):
        with self._lock:
            key = self._get_cache_key(query)
            self.cache[key] = (results, datetime.now())

            # Evict the oldest entries once the cache outgrows max_size.
            if len(self.cache) > self.max_size:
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
    Web search over synchronous HTTP, run in a worker thread, with connection
    pooling and a result cache.
    """

    name = "web_searcher"
    description = "Searches the web for up-to-date information on a given topic."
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
            max_size=config.get("cache_max_size", 1000),
        )
        self.max_results = config.get("max_results", 10)
        self.providers = self._initialize_providers()
        self.date_context_mix = DateContextMixin()

    def _initialize_providers(self) -> List[SearchProvider]:
        """Build the configured providers; at least one is required."""
        providers = []

        if "google_api_key" in self.config and "google_search_engine_id" in self.config:
            try:
                provider = GooglePSEProvider(
                    self.config["google_api_key"],
                    self.config["google_search_engine_id"],
                )
                providers.append(provider)
                logger.info("Initialized Google PSE provider")
            except Exception as e:
                logger.error(f"Failed to initialize Google PSE: {e}")

        if not providers:
            raise ConfigurationError("No search providers could be initialized")

        return providers

    async def acall(self, tool_input: WebSearchInput) -> ToolOutput:
        """Run the search in a worker thread and return the JSON results as a TextResult."""
        result = await asyncio.to_thread(
            self._search,
            tool_input.query,
            search_type=tool_input.search_type,
            extract_content=tool_input.extract_content,
        )
        return TextResult(result=result)

    def _search(
        self,
        tool_input: str,
        search_type: str = "general",
        extract_content: bool = False,
    ) -> str:
        """
        Perform a web search for the query.

        Args:
            tool_input: The search query.
            search_type: Type of search (general, news, academic, etc.).
            extract_content: Accepted for the schema; page content is not fetched.

        Returns:
            JSON string with search results, or with an error.
        """
        try:
            tool_input = self.date_context_mix.enhance_with_date(tool_input)

            cached = self.cache.get(tool_input)
            if cached:
                return json.dumps(
                    {
                        "results": cached,
                        "from_cache": True,
                        "timestamp": datetime.now().isoformat(),
                    },
                    indent=2,
                )

            enhanced_query = self._enhance_query(tool_input, search_type)
            logger.info("Searching for: %s", enhanced_query)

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
                    error_msg = f"{provider.name}: {str(e)}"
                    logger.warning("%s", error_msg)
                    errors.append(error_msg)
                    continue

            if not results:
                logger.error("All providers failed. Errors: %s", str(errors))
                return json.dumps(
                    {
                        "error": "All search providers failed",
                        "details": errors,
                        "query": tool_input,
                    },
                    indent=2,
                )

            ranked_results = self._rank_results(results, tool_input)

            self.cache.set(tool_input, ranked_results)

            # ensure_ascii is load-bearing here, not cosmetic: the results
            # carry untrusted third-party text, and escaping every control
            # and non-ASCII character to inert \\uXXXX is what keeps an
            # invisible or newline character in a snippet from smuggling a
            # hidden payload or a forged line into the observation.
            return json.dumps(
                {
                    "query": tool_input,
                    "enhanced_query": enhanced_query,
                    "search_type": search_type,
                    "results": ranked_results,
                    "timestamp": datetime.now().isoformat(),
                },
                indent=2,
                ensure_ascii=True,
            )

        except Exception as e:
            logger.error("Unexpected error in search: %s", str(e), exc_info=True)
            return json.dumps(
                {"error": "Search failed", "details": str(e), "query": tool_input},
                indent=2,
            )

    def _enhance_query(self, query: str, search_type: str) -> str:
        """Add search-type keywords and, for "past N years" queries, a year range."""

        enhancements = {
            SearchType.NEWS.value: f"{query} news {datetime.now().year}",
            SearchType.ACADEMIC.value: f"{query} research paper scholarly",
            SearchType.CODE.value: f"{query} programming code example",
            SearchType.FINANCIAL.value: f"{query} finance market data",
        }

        enhanced = enhancements.get(search_type, query)

        query_lower = query.lower()

        if "past" in query_lower or "last" in query_lower:
            import re

            years_match = re.search(r"(\d+)\s*years?", query_lower)
            if years_match:
                years = int(years_match.group(1))
                enhanced += f" {datetime.now().year - years}-{datetime.now().year}"

        return enhanced

    def _rank_results(self, results: List[Dict], original_query: str) -> List[Dict]:
        """Score results by term overlap, trusted domain, and data-source hints, then sort."""
        query_terms = set(original_query.lower().split())

        for result in results:
            score = 0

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
                ".org": 4,
            }

            for domain, bonus in trusted_domains.items():
                if domain in url:
                    score += bonus
                    break

            # Data source indicators
            if any(
                indicator in text for indicator in ["download", "csv", "api", "dataset"]
            ):
                score += 10

            result["relevance_score"] = score

        return sorted(results, key=lambda x: x.get("relevance_score", 0), reverse=True)
