import asyncio
import hashlib
import json
import os
import threading
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from pydantic import BaseModel, Field

from fairlib.core.errors import ConfigurationError, ToolInvocationError
from fairlib.core.interfaces.search import SearchProvider
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    TextResult,
    ToolOutput,
)
from fairlib.core.limits import (
    bounded,
    exact_str,
    exception_type_name,
    optional_str,
    scrub_provider_text,
)
from fairlib.core.log import get_logger
from fairlib.core.prompts import DateContextMixin
from fairlib.modules.memory.web_ingest import canonicalize_url


class WebSearchInput(BaseModel):
    """A web search query and its options."""

    query: str = Field(description="The search query.")
    search_type: str = Field(
        default="general", description="Type of search (general, news, academic, etc.)."
    )
    extract_content: bool = Field(
        default=False, description="Whether to extract full page content."
    )


logger = get_logger(__name__)


def _result_rows(data: Dict[str, Any], key: str) -> List[Any]:
    rows = data.get(key)
    return rows if isinstance(rows, list) else []


def _usable_http_url(url: str) -> bool:
    """True when url is http(s) with a hostname (rejects scheme shells)."""
    if not url:
        return False
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


def _canonicalize_result_urls(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return copies with URL-like fields passed through canonicalize_url.

    Hits whose primary url/link cannot be canonicalized are dropped entirely so
    blank URLs do not consume max_results slots or inflate discovery counts.
    """
    url_keys = ("url", "display_url", "link")
    sanitized: List[Dict[str, Any]] = []
    for item in results:
        row = dict(item)
        for key in url_keys:
            raw = row.get(key)
            if not raw:
                continue
            # Empty canonicalize means drop the secret-bearing original.
            row[key] = canonicalize_url(str(raw))
        primary = row.get("url") or row.get("link") or ""
        if not _usable_http_url(primary):
            continue
        sanitized.append(row)
    return sanitized


def _normalize_result(
    result: Dict[str, Any], *, provider: str, query: str
) -> Dict[str, Any]:
    """Ensure every provider returns the same downstream schema."""
    normalized = {
        "title": optional_str(result.get("title")) or "",
        "url": optional_str(result.get("url")) or "",
        "snippet": optional_str(result.get("snippet")) or "",
        "raw_content": result.get("raw_content"),
        "date_published": result.get("date_published"),
        "author": result.get("author"),
        "source_provider": provider,
        "original_query": query,
    }
    # Preserve legacy/extra fields for backwards compatibility.
    for key, value in result.items():
        if key not in normalized and key != "relevance_score":
            normalized[key] = value
    return normalized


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

    @property
    def network_egress(self) -> Tuple[Tuple[str, int], ...]:
        return (("www.googleapis.com", 443),)

    def search(
        self,
        query: str,
        *,
        count: int = 10,
        search_type: str = "general",
        extract_content: bool = False,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        del search_type, extract_content  # Google PSE returns snippets only.
        params = {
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

        headers = {"X-Goog-Api-Key": self.api_key}

        try:
            with self._session_lock:
                response = self.session.get(
                    self.base_url,
                    params=params,
                    headers=headers,
                    timeout=10,
                )

            if response.status_code == 200:
                return self._parse_results(response.json(), query)
            if response.status_code == 429:
                raise ToolInvocationError(
                    "Google PSE rate limit exceeded", tool_name="web_searcher"
                )
            try:
                error_data = response.json()
            except ValueError as exc:
                raise ToolInvocationError(
                    "Google PSE search failed",
                    tool_name="web_searcher",
                ) from exc
            error_obj = error_data.get("error") if isinstance(error_data, dict) else {}
            if not isinstance(error_obj, dict):
                error_obj = {}
            error_msg = error_obj.get("message", "Unknown error")
            raise ToolInvocationError(
                f"Google PSE search failed: {bounded(scrub_provider_text(error_msg), 500)}",
                tool_name="web_searcher",
            )

        except requests.Timeout:
            raise ToolInvocationError(
                "Google PSE search timed out", tool_name="web_searcher"
            )
        except requests.RequestException as e:
            # Never embed str(e): it can include a URL that carried the API key.
            raise ToolInvocationError(
                "Network error during Google PSE search",
                tool_name="web_searcher",
            ) from e

    def _parse_results(self, data: Dict, query: str) -> List[Dict[str, Any]]:
        results = []
        search_info = data.get("searchInformation", {})
        total_results = search_info.get("totalResults", "0")

        for item in _result_rows(data, "items"):
            if not isinstance(item, dict):
                continue
            result = {
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "display_url": item.get("displayLink", ""),
                "snippet": item.get("snippet", ""),
                "raw_content": None,
                "source": "Google",
                "total_results": total_results,
                "original_query": query,
            }

            if "pagemap" in item:
                pagemap = item["pagemap"]
                tags = pagemap.get("metatags") if isinstance(pagemap, dict) else None
                first = tags[0] if isinstance(tags, list) and tags else None
                if isinstance(first, dict):
                    result["date_published"] = (
                        first.get("article:published_time")
                        or first.get("published_time")
                        or first.get("publication_date")
                    )
                    result["author"] = first.get("author")
                    result["description"] = first.get("og:description")

            results.append(_normalize_result(result, provider="google", query=query))

        return results


class TavilySearchProvider(SearchProvider):
    """Tavily-backed live web search with optional cleaned page content."""

    base_url = "https://api.tavily.com/search"

    def __init__(self, api_key: str, *, search_depth: str = "advanced"):
        self.api_key = api_key
        self.search_depth = search_depth
        self.session = requests.Session()
        self._session_lock = threading.Lock()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "fair-llm/WebSearcherTool",
            }
        )

    @property
    def name(self) -> str:
        return "Tavily"

    @property
    def network_egress(self) -> Tuple[Tuple[str, int], ...]:
        return (("api.tavily.com", 443),)

    def search(
        self,
        query: str,
        *,
        count: int = 10,
        search_type: str = "general",
        extract_content: bool = False,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        topic = {"news": "news", "financial": "finance"}.get(search_type, "general")
        payload = {
            "query": query,
            "search_depth": kwargs.get("search_depth", self.search_depth),
            "max_results": min(count, 20),
            "topic": topic,
            "include_answer": False,
            "include_raw_content": "markdown" if extract_content else False,
            "safe_search": True,
        }

        try:
            with self._session_lock:
                response = self.session.post(
                    self.base_url,
                    json=payload,
                    timeout=20,
                )

            if response.status_code == 200:
                return self._parse_results(response.json(), query)
            if response.status_code == 401:
                raise ToolInvocationError(
                    "Tavily authentication failed", tool_name="web_searcher"
                )
            if response.status_code == 429:
                raise ToolInvocationError(
                    "Tavily rate limit exceeded", tool_name="web_searcher"
                )
            try:
                error_data = response.json()
                error_msg = error_data.get("detail") or error_data.get(
                    "error", "Unknown error"
                )
            except ValueError:
                error_msg = exact_str(response.text) or "Unknown error"
            raise ToolInvocationError(
                f"Tavily search failed: {bounded(scrub_provider_text(error_msg), 500)}",
                tool_name="web_searcher",
            )

        except requests.Timeout:
            raise ToolInvocationError(
                "Tavily search timed out", tool_name="web_searcher"
            )
        except requests.RequestException as e:
            raise ToolInvocationError(
                "Network error during Tavily search",
                tool_name="web_searcher",
            ) from e

    def _parse_results(self, data: Dict, query: str) -> List[Dict[str, Any]]:
        results = []
        for item in _result_rows(data, "results"):
            if not isinstance(item, dict):
                continue
            result = {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "snippet": item.get("content", ""),
                "raw_content": item.get("raw_content"),
                "date_published": item.get("published_date"),
                "author": item.get("author"),
                "relevance_score": item.get("score"),
            }
            results.append(_normalize_result(result, provider="tavily", query=query))
        return results


class ExaSearchProvider(SearchProvider):
    """Exa-backed web search with optional full text or highlights."""

    base_url = "https://api.exa.ai/search"

    def __init__(
        self,
        api_key: str,
        *,
        search_type: str = "auto",
        content_mode: str = "text",
    ):
        self.api_key = api_key
        self.search_type = search_type
        self.content_mode = content_mode
        self.session = requests.Session()
        self._session_lock = threading.Lock()
        self.session.headers.update(
            {
                "x-api-key": api_key,
                "Content-Type": "application/json",
                "User-Agent": "fair-llm/WebSearcherTool",
            }
        )

    @property
    def name(self) -> str:
        return "Exa"

    @property
    def network_egress(self) -> Tuple[Tuple[str, int], ...]:
        return (("api.exa.ai", 443),)

    def search(
        self,
        query: str,
        *,
        count: int = 10,
        search_type: str = "general",
        extract_content: bool = False,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        del search_type
        mode = kwargs.get("content_mode", self.content_mode)
        if extract_content:
            mode = "text"
        payload: Dict[str, Any] = {
            "query": query,
            "type": kwargs.get("exa_search_type", self.search_type),
            "numResults": min(count, 20),
        }
        if mode == "highlights":
            payload["contents"] = {
                "highlights": {"query": query, "maxCharacters": 4000},
            }
        else:
            payload["contents"] = {"text": {"maxCharacters": 12000}}

        try:
            with self._session_lock:
                response = self.session.post(
                    self.base_url,
                    json=payload,
                    timeout=20,
                )

            if response.status_code == 200:
                return self._parse_results(response.json(), query, mode=mode)
            if response.status_code == 401:
                raise ToolInvocationError(
                    "Exa authentication failed", tool_name="web_searcher"
                )
            if response.status_code == 429:
                raise ToolInvocationError(
                    "Exa rate limit exceeded", tool_name="web_searcher"
                )
            try:
                error_data = response.json()
                error_msg = error_data.get("error") or error_data.get(
                    "message", "Unknown error"
                )
            except ValueError:
                error_msg = exact_str(response.text) or "Unknown error"
            raise ToolInvocationError(
                f"Exa search failed: {bounded(scrub_provider_text(error_msg), 500)}",
                tool_name="web_searcher",
            )

        except requests.Timeout:
            raise ToolInvocationError("Exa search timed out", tool_name="web_searcher")
        except requests.RequestException as e:
            raise ToolInvocationError(
                "Network error during Exa search",
                tool_name="web_searcher",
            ) from e

    def _parse_results(
        self, data: Dict, query: str, *, mode: str = "text"
    ) -> List[Dict[str, Any]]:
        results = []
        for item in _result_rows(data, "results"):
            if not isinstance(item, dict):
                continue
            text = item.get("text") or ""
            highlights = item.get("highlights") or []
            if mode == "highlights" and highlights:
                raw_content = "\n\n".join(highlights)
            else:
                raw_content = text or None
            result = {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "snippet": text[:500] if text else "",
                "raw_content": raw_content,
                "date_published": item.get("publishedDate"),
                "author": item.get("author"),
                "relevance_score": item.get("score"),
            }
            results.append(_normalize_result(result, provider="exa", query=query))
        return results


class SearchCache:
    """Thread-safe in-memory cache of search results with a TTL."""

    def __init__(self, ttl_seconds: int = 3600, max_size: int = 1000):
        self.cache: Dict[str, tuple[List[Dict], datetime]] = {}
        self.ttl = timedelta(seconds=ttl_seconds)
        self.max_size = max_size
        self._lock = threading.RLock()

    def get(
        self,
        query: str,
        *,
        search_type: str = "general",
        extract_content: bool = False,
    ) -> Optional[List[Dict]]:
        with self._lock:
            key = self._get_cache_key(query, search_type, extract_content)
            if key in self.cache:
                entry, timestamp = self.cache[key]
                if datetime.now() - timestamp < self.ttl:
                    logger.debug("Cache hit for query: %s", query)
                    # Shallow-copy list and each result dict so callers cannot
                    # mutate the stored entry (append or in-place field edits).
                    return [dict(item) for item in entry]
                del self.cache[key]
            return None

    def set(
        self,
        query: str,
        results: List[Dict],
        *,
        search_type: str = "general",
        extract_content: bool = False,
    ) -> None:
        with self._lock:
            key = self._get_cache_key(query, search_type, extract_content)
            self.cache[key] = ([dict(item) for item in results], datetime.now())

            if len(self.cache) > self.max_size:
                sorted_items = sorted(self.cache.items(), key=lambda x: x[1][1])
                overflow = len(self.cache) - self.max_size
                for old_key, _ in sorted_items[:overflow]:
                    del self.cache[old_key]

    def _get_cache_key(
        self, query: str, search_type: str, extract_content: bool
    ) -> str:
        raw = json.dumps([query, search_type, extract_content], separators=(",", ":"))
        return hashlib.md5(raw.encode()).hexdigest()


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
        targets = {
            target for provider in self.providers for target in provider.network_egress
        }
        self.network_egress = tuple(sorted(targets))

    def _initialize_providers(self) -> List[SearchProvider]:
        """Build the configured providers; at least one is required."""
        providers: List[SearchProvider] = []

        if "google_api_key" in self.config and "google_search_engine_id" in self.config:
            try:
                provider = GooglePSEProvider(
                    self.config["google_api_key"],
                    self.config["google_search_engine_id"],
                )
                providers.append(provider)
                logger.info("Initialized Google PSE provider")
            except Exception as e:
                logger.error("Failed to initialize Google PSE: %s", e)

        tavily_key = self.config.get("tavily_api_key") or os.getenv("TAVILY_API_KEY")
        if tavily_key:
            try:
                provider = TavilySearchProvider(
                    tavily_key,
                    search_depth=self.config.get("search_depth", "advanced"),
                )
                providers.append(provider)
                logger.info("Initialized Tavily provider")
            except Exception as e:
                logger.error("Failed to initialize Tavily: %s", e)

        exa_key = self.config.get("exa_api_key") or os.getenv("EXA_API_KEY")
        if exa_key:
            try:
                provider = ExaSearchProvider(
                    exa_key,
                    search_type=self.config.get("exa_search_type", "auto"),
                    content_mode=self.config.get("exa_content_mode", "text"),
                )
                providers.append(provider)
                logger.info("Initialized Exa provider")
            except Exception as e:
                logger.error("Failed to initialize Exa: %s", e)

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

    def search_results(
        self,
        query: str,
        *,
        search_type: str = "general",
        extract_content: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Programmatic search API returning ranked, normalized result dicts.

        Raises:
            ToolInvocationError: When all providers fail.
        """
        enhanced_query = self.date_context_mix.enhance_with_date(query)
        cached = self.cache.get(
            enhanced_query,
            search_type=search_type,
            extract_content=extract_content,
        )
        if cached is not None:
            return cached

        try:
            search_query = self._enhance_query(enhanced_query, search_type)
        except (ValueError, OverflowError) as exc:
            raise ToolInvocationError(
                "Invalid search query",
                tool_name="web_searcher",
            ) from exc
        errors: List[str] = []
        ranked: List[Dict[str, Any]] = []
        provider_succeeded = False

        for provider in self.providers:
            try:
                batch = provider.search(
                    search_query,
                    count=self.max_results,
                    search_type=search_type,
                    extract_content=extract_content,
                )
                # Empty or all-uncanonicalizable batches fall through to the next provider.
                if batch:
                    try:
                        cleaned = _canonicalize_result_urls(
                            self._rank_results(batch, query)
                        )
                    except Exception as e:
                        errors.append(
                            f"{provider.name}: {bounded(scrub_provider_text(e), 500)}"
                        )
                        continue
                    provider_succeeded = True
                    if cleaned:
                        ranked = cleaned
                        break
                else:
                    provider_succeeded = True
            except Exception as e:
                errors.append(
                    f"{provider.name}: {bounded(scrub_provider_text(e), 500)}"
                )

        if not provider_succeeded:
            raise ToolInvocationError(
                f"All search providers failed: {'; '.join(errors)}",
                tool_name="web_searcher",
            )

        self.cache.set(
            enhanced_query,
            ranked,
            search_type=search_type,
            extract_content=extract_content,
        )
        return ranked

    def _search(
        self,
        tool_input: str,
        search_type: str = "general",
        extract_content: bool = False,
    ) -> str:
        """Perform a web search for the query and return a JSON string."""
        try:
            tool_input = self.date_context_mix.enhance_with_date(tool_input)

            cached = self.cache.get(
                tool_input,
                search_type=search_type,
                extract_content=extract_content,
            )
            # Empty hit lists are valid cache entries (same as search_results).
            if cached is not None:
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

            ranked_results: List[Dict[str, Any]] = []
            errors = []
            provider_succeeded = False

            for provider in self.providers:
                try:
                    logger.info("Trying provider: %s", provider.name)
                    batch = provider.search(
                        enhanced_query,
                        count=self.max_results,
                        search_type=search_type,
                        extract_content=extract_content,
                    )
                    if batch:
                        try:
                            cleaned = _canonicalize_result_urls(
                                self._rank_results(batch, tool_input)
                            )
                        except Exception as e:
                            error_msg = (
                                f"{provider.name}: "
                                f"{bounded(scrub_provider_text(e), 500)}"
                            )
                            logger.warning("%s", error_msg)
                            errors.append(error_msg)
                            continue
                        provider_succeeded = True
                        if cleaned:
                            ranked_results = cleaned
                            logger.info(
                                "Got %d results from %s",
                                len(ranked_results),
                                provider.name,
                            )
                            break
                    else:
                        provider_succeeded = True

                except Exception as e:
                    error_msg = (
                        f"{provider.name}: {bounded(scrub_provider_text(e), 500)}"
                    )
                    logger.warning("%s", error_msg)
                    errors.append(error_msg)
                    continue

            if not provider_succeeded:
                logger.error("All providers failed. Errors: %s", str(errors))
                raise ToolInvocationError(
                    f"All search providers failed: {'; '.join(errors)}",
                    tool_name="web_searcher",
                )

            self.cache.set(
                tool_input,
                ranked_results,
                search_type=search_type,
                extract_content=extract_content,
            )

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

        except ToolInvocationError:
            raise
        except Exception as e:
            logger.error(
                "Unexpected error in search: %s: %s",
                exception_type_name(e),
                scrub_provider_text(e),
            )
            raise ToolInvocationError(
                f"Search failed: {bounded(scrub_provider_text(e), 500)}",
                tool_name="web_searcher",
            ) from e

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

            years_match = re.search(r"(\d{1,3})\s*years?", query_lower)
            if years_match:
                years = int(years_match.group(1))
                enhanced += f" {datetime.now().year - years}-{datetime.now().year}"

        return enhanced

    def _rank_results(self, results: List[Dict], original_query: str) -> List[Dict]:
        """Score results by term overlap, trusted domain, and data-source hints, then sort."""
        query_terms = set(original_query.lower().split())

        for result in results:
            score = 0

            title = optional_str(result.get("title")) or ""
            snippet = optional_str(result.get("snippet")) or ""
            url = optional_str(result.get("url")) or ""
            result["title"] = title
            result["snippet"] = snippet
            text = (title + " " + snippet).lower()

            for term in query_terms:
                score += text.count(term) * 2

            if original_query.lower() in text:
                score += 20

            url = url.lower()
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

            if any(
                indicator in text for indicator in ["download", "csv", "api", "dataset"]
            ):
                score += 10

            provider_score = result.get("relevance_score")
            if isinstance(provider_score, (int, float)):
                score += int(provider_score * 10)

            result["relevance_score"] = score

        return sorted(results, key=lambda x: x.get("relevance_score", 0), reverse=True)
