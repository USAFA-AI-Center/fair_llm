import asyncio
import json
import re
import threading
from datetime import datetime
from io import BytesIO, StringIO
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

try:
    import PyPDF2
except (
    ImportError
):  # pragma: no cover - compatibility fallback for environments with pypdf only
    import pypdf as PyPDF2
from urllib.parse import urlunparse

from fairlib import Message
from fairlib.core.errors import (
    CapabilityDeniedError,
    ConfigurationError,
    DocumentProcessingError,
    EgressPolicyDeniedError,
    NetworkEgressDeniedError,
    ToolInvocationError,
)
from fairlib.core.interfaces.llm import AbstractChatModel
from fairlib.core.interfaces.security import AbstractSecurityManager
from fairlib.core.interfaces.tools import (
    AbstractTool,
    SideEffect,
    StringInput,
    TextResult,
    ToolOutput,
)
from fairlib.core.limits import bounded, exception_text, limit
from fairlib.core.log import get_logger
from fairlib.core.prompts import DateContextMixin

logger = get_logger(__name__)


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


def _prompt_text(text: str) -> str:
    """Fetched text, bounded before it enters a prompt.

    Every prompt this module builds routes untrusted fetched text through
    here (limits.extraction.max_llm_text_chars; 0 = unlimited): page,
    document, and table text, and the fetch's resolved URL, which the
    server chose through its redirects.
    """
    return bounded(text, limit("limits", "extraction", "max_llm_text_chars"))


def _prompt_context(context: str) -> str:
    """The extraction context (search-result text), bounded for a prompt or metadata.

    Every prompt this module builds routes the context through here
    (limits.extraction.max_context_chars; 0 = unlimited).
    """
    return bounded(context, limit("limits", "extraction", "max_context_chars"))


class ExtractedData(BaseModel):
    """One extracted dataset and where it came from."""

    source_url: str = Field(..., description="URL where data was extracted from")
    data_type: str = Field(..., description="Type of data (table, time_series, etc.)")
    columns: List[str] = Field(..., description="Column names of the extracted data")
    rows: List[List[Any]] = Field(..., description="Rows of data as lists of values")
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )
    extraction_method: str = Field(..., description="Method used to extract data")
    confidence_score: float = Field(
        default=1.0, description="Confidence in extraction quality"
    )


class URLCleaner:
    """URL cleanup helpers."""

    @staticmethod
    def clean_url(url: str) -> str:
        """Strip quotes and trailing punctuation from a URL and ensure it has a scheme."""
        if not url:
            return url

        url = url.strip("\"'")

        # Trailing punctuation is stripped from the base only, so a query string keeps its own.
        if "?" in url:
            base, params = url.split("?", 1)
            base = base.rstrip(";:,.")
            url = f"{base}?{params}"
        else:
            url = url.rstrip(";:,.")

        url = re.sub(r"/;$", "/", url)
        url = re.sub(r";\s*$", "", url)
        url = re.sub(r",\s*$", "", url)

        try:
            from urllib.parse import unquote

            url = unquote(url)
        except Exception:
            pass

        try:
            parsed = urlparse(url)
            if not parsed.scheme:
                url = "https://" + url
                parsed = urlparse(url)
            url = urlunparse(parsed)
        except Exception:
            logger.warning(f"Could not parse URL: {url}")

        return url

    @staticmethod
    def extract_urls_from_text(text: str) -> List[str]:
        """Find the URLs in free text and return them cleaned and de-duplicated."""
        # The pattern stops at whitespace and common sentence delimiters.
        url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+(?=[;\s,.]|$)'
        urls = re.findall(url_pattern, text)

        cleaned_urls = []
        for url in urls:
            cleaned = URLCleaner.clean_url(url)
            if cleaned and cleaned not in cleaned_urls:
                cleaned_urls.append(cleaned)

        return cleaned_urls


class ContentFetcher:
    """Fetches URL content with a size cap and network-egress validation."""

    def __init__(
        self,
        timeout: int = 15,
        max_size: int = 10 * 1024 * 1024,
        security_manager: Optional[AbstractSecurityManager] = None,
        *,
        tool_name: str,
    ) -> None:
        self.timeout = timeout
        self.max_size = max_size
        self.security_manager = security_manager
        self.tool_name = tool_name
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
        )
        self._session_lock = threading.Lock()

    def fetch(self, url: str) -> Tuple[Optional[bytes], Optional[str], Dict[str, Any]]:
        """Fetch url; one fetch at a time per fetcher, since the shared
        requests.Session is not safe to use from two threads at once."""
        with self._session_lock:
            return self._fetch(url)

    def _fetch(self, url: str) -> Tuple[Optional[bytes], Optional[str], Dict[str, Any]]:
        """Fetch a URL.

        Returns (content_bytes, content_type, metadata). On a fetch failure the
        first two are None and metadata carries the error.
        """
        # Prefer ambient manager (worker attenuation) over the construction-time
        # injection so spawn-scoped child bags reach input-derived hosts.
        from fairlib.core.security_context import current_security_manager

        security = current_security_manager() or self.security_manager
        if security is None:
            raise ConfigurationError(
                f"ContentFetcher '{self.tool_name}' refuses to fetch without a "
                "bound security manager; bind one at construction or via "
                "security context."
            )
        parsed = urlparse(url)
        host = parsed.hostname
        port = parsed.port
        scheme = (parsed.scheme or "").lower()
        if port is None:
            port = 443 if scheme == "https" else 80
        # Fail closed: hostless / non-http(s) schemes must not skip egress.
        if scheme not in {"http", "https"} or not host:
            raise NetworkEgressDeniedError(
                f"Network fetch refuses non-http(s) or hostless URL ({url!r}).",
                host=host or "",
                port=port,
                tool_name=self.tool_name,
            )
        try:
            security.validate_network_egress(host, port)
        except CapabilityDeniedError as exc:
            # Bag host denial: keep local host/port (IPv6-safe); do not
            # re-parse exc.resource.
            raise NetworkEgressDeniedError(
                str(exc),
                host=host,
                port=port,
                tool_name=self.tool_name,
            ) from exc
        except EgressPolicyDeniedError as exc:
            raise NetworkEgressDeniedError(
                str(exc),
                host=exc.host,
                port=exc.port,
                tool_name=self.tool_name,
            ) from exc
        try:
            response = self.session.get(
                url, timeout=self.timeout, stream=True, allow_redirects=False
            )
            # Connect-then-recheck: DNS may rebind between validate and connect.
            # Refuse the body when the peer is missing or blocked.
            peer_ip = _peer_ip_from_response(response)
            if peer_ip is None:
                response.close()
                raise NetworkEgressDeniedError(
                    f"Network egress to {host}:{port} could not be verified "
                    "(no peer address after connect).",
                    host=host or "",
                    port=port,
                    tool_name=self.tool_name,
                )
            validate_peer = getattr(security, "validate_connected_peer", None)
            try:
                if callable(validate_peer):
                    validate_peer(peer_ip, port)
                else:
                    # Duck managers without the hook still get denylist recheck.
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
                    tool_name=self.tool_name,
                ) from exc
            if 300 <= response.status_code < 400:
                raise ToolInvocationError(
                    f"Redirect response ({response.status_code}) from {url}; "
                    "redirects are disabled for egress safety.",
                    tool_name=self.tool_name,
                    kind=ToolInvocationError.Kind.EGRESS_DENIED,
                    retryable=False,
                )
            response.raise_for_status()

            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > self.max_size:
                raise DocumentProcessingError(
                    f"Content too large: {content_length} bytes"
                )

            # Read content in chunks to respect max_size
            content = BytesIO()
            size = 0
            for chunk in response.iter_content(chunk_size=8192):
                size += len(chunk)
                if size > self.max_size:
                    raise DocumentProcessingError(
                        f"Content too large: >{self.max_size} bytes"
                    )
                content.write(chunk)

            content_bytes = content.getvalue()
            content_type = response.headers.get("Content-Type", "").lower()

            metadata = {
                "status_code": response.status_code,
                "headers": dict(response.headers),
                "encoding": response.encoding,
                "url": response.url,
            }

            return content_bytes, content_type, metadata

        except (ToolInvocationError, NetworkEgressDeniedError, ConfigurationError):
            raise
        except Exception as e:
            logger.error(f"Failed to fetch {url}: {str(e)}")
            return None, None, {"error": str(e)}


class GenericAPIConstructor:
    """Uses the LLM to turn API documentation, a data portal, or a form into a data-retrieval request."""

    def __init__(self, llm: AbstractChatModel):
        self.llm = llm

    def analyze_and_construct_url(
        self, base_url: str, extracted_content: Dict[str, Any], user_context: str
    ) -> Optional[Dict[str, Any]]:
        """Classify the extracted content and build a retrieval strategy for it, or None."""
        content_type = self._identify_content_type(extracted_content)

        if content_type == "api_documentation":
            return self._handle_api_documentation(
                base_url, extracted_content, user_context
            )
        elif content_type == "data_portal":
            return self._handle_data_portal(extracted_content, user_context)
        elif content_type == "form_interface":
            return self._handle_form_interface(
                base_url, extracted_content, user_context
            )
        else:
            return None

    def _identify_content_type(self, content: Dict[str, Any]) -> str:
        """Classify content as API documentation, a data portal, a form interface, or unknown."""
        if self._looks_like_api_docs(content):
            return "api_documentation"

        if self._has_download_indicators(content):
            return "data_portal"

        if self._looks_like_form_params(content):
            return "form_interface"

        return "unknown"

    def _looks_like_api_docs(self, content: Dict[str, Any]) -> bool:
        """Check if content appears to be API documentation."""
        api_indicators = [
            "parameter",
            "endpoint",
            "request",
            "response",
            "format",
            "api",
            "method",
            "authorization",
            "query",
            "param",
        ]

        if "columns" in content and content["columns"]:
            columns_text = " ".join(str(col).lower() for col in content["columns"])
            if "rows" in content and content["rows"]:
                rows_text = " ".join(
                    str(item).lower() for row in content["rows"][:5] for item in row
                )
                combined_text = columns_text + " " + rows_text

                matches = sum(
                    1 for indicator in api_indicators if indicator in combined_text
                )
                return matches >= 2

        return False

    def _has_download_indicators(self, content: Dict[str, Any]) -> bool:
        """Check if content mentions downloads or exportable files."""

        download_indicators = [
            "download",
            "export",
            "csv",
            "json",
            "excel",
            "pdf",
            "get data",
        ]

        content_str = json.dumps(content).lower()
        return any(indicator in content_str for indicator in download_indicators)

    def _looks_like_form_params(self, content: Dict[str, Any]) -> bool:
        """Check if content appears to be form parameters."""

        form_indicators = [
            "select",
            "choose",
            "option",
            "dropdown",
            "checkbox",
            "input",
        ]

        content_str = json.dumps(content).lower()
        return any(indicator in content_str for indicator in form_indicators)

    def _handle_api_documentation(
        self, base_url: str, content: Dict[str, Any], user_context: str
    ) -> Optional[Dict[str, Any]]:
        """Ask the LLM to construct an API URL from documentation."""

        prompt = f"""
Analyze this API documentation and construct a valid API URL to fetch data.

User's Request: {_prompt_context(user_context)}

Base URL: {_prompt_text(base_url)}

Documentation Content:
{_prompt_text(json.dumps(content, indent=2))}

Instructions:
1. Identify the required and optional parameters
2. Based on the user's request, determine appropriate values for each parameter
3. Construct a complete, valid API URL
4. If there are example values or formats shown, use them as guidance

Output a JSON object with:
{{
    "url": "complete API URL",
    "method": "GET or POST",
    "headers": {{}},  // if any special headers needed
    "explanation": "brief explanation of parameter choices"
}}
"""

        try:
            response = self.llm.chat([Message(role="system", content=prompt)])
            response = _strip_code_fences(response)
            result = json.loads(response)
            return result
        except Exception as e:
            logger.error(f"Failed to construct API URL: {str(e)}")
            return None

    def _handle_data_portal(
        self, content: Dict[str, Any], user_context: str
    ) -> Optional[Dict[str, Any]]:
        """Ask the LLM to pick the best download links from a data portal page."""

        prompt = f"""
Analyze this data portal content and identify the best data source to download.

User's Request: {_prompt_context(user_context)}

Available Content:
{_prompt_text(json.dumps(content, indent=2))}

Instructions:
1. Identify available data files or links
2. Choose the most relevant one based on the user's request
3. Prefer machine-readable formats (CSV, JSON) over PDFs
4. If multiple options exist, choose the most comprehensive one

Output a JSON object with:
{{
    "download_urls": ["url1", "url2"],  // in order of preference
    "format": "csv/json/excel",
    "explanation": "why these files were chosen"
}}
"""

        try:
            response = self.llm.chat([Message(role="system", content=prompt)])
            response = _strip_code_fences(response)
            result = json.loads(response)
            return result
        except Exception as e:
            logger.error(f"Failed to identify download links: {str(e)}")
            return None

    def _handle_form_interface(
        self, base_url: str, content: Dict[str, Any], user_context: str
    ) -> Optional[Dict[str, Any]]:
        """Ask the LLM to construct a form submission."""

        prompt = f"""
This appears to be a form-based data interface. Construct the appropriate form submission.

User's Request: {_prompt_context(user_context)}

Form Elements Found:
{_prompt_text(json.dumps(content, indent=2))}

Base URL: {_prompt_text(base_url)}

Instructions:
1. Identify form fields and their possible values
2. Based on the user's request, fill in appropriate values
3. Construct either a GET URL with parameters or POST data

Output a JSON object with:
{{
    "url": "form submission URL",
    "method": "GET or POST",
    "params": {{}},  // for GET
    "data": {{}},    // for POST
    "explanation": "form field choices"
}}
"""

        try:
            response = self.llm.chat([Message(role="system", content=prompt)])
            response = _strip_code_fences(response)
            result = json.loads(response)
            return result
        except Exception as e:
            logger.error(f"Failed to construct form submission: {str(e)}")
            return None


class HTMLDataParser:
    """Extracts tables and definition lists from HTML."""

    def extract_tables(self, html: str, url: str) -> List[ExtractedData]:
        """Extract every table in the HTML as an ExtractedData."""
        soup = BeautifulSoup(html, "html.parser")
        extracted_data = []

        tables = soup.find_all("table")
        for i, table in enumerate(tables):
            try:
                df = pd.read_html(StringIO(str(table)))[0]

                if df.columns.nlevels > 1:
                    df.columns = [" ".join(col).strip() for col in df.columns.values]
                else:
                    df.columns = [str(col).strip() for col in df.columns]

                extracted = ExtractedData(
                    source_url=url,
                    data_type="table",
                    columns=df.columns.tolist(),
                    rows=df.values.tolist(),
                    metadata={
                        "table_index": i,
                        "shape": df.shape,
                        "extraction_time": datetime.now().isoformat(),
                    },
                    extraction_method="html_table_parser",
                    confidence_score=0.9,
                )
                extracted_data.append(extracted)

            except Exception as e:
                logger.warning(f"Failed to parse table {i} from {url}: {str(e)}")

        return extracted_data

    def extract_structured_lists(self, html: str, url: str) -> List[ExtractedData]:
        """Extract definition lists as term and definition pairs."""
        soup = BeautifulSoup(html, "html.parser")
        extracted_data = []

        # Definition lists are commonly used for key-value data.
        for dl in soup.find_all("dl"):
            terms = [dt.get_text(strip=True) for dt in dl.find_all("dt")]
            definitions = [dd.get_text(strip=True) for dd in dl.find_all("dd")]

            if terms and definitions:
                data = ExtractedData(
                    source_url=url,
                    data_type="definition_list",
                    columns=["term", "definition"],
                    rows=[[t, d] for t, d in zip(terms, definitions)],
                    metadata={"list_type": "dl"},
                    extraction_method="html_list_parser",
                    confidence_score=0.8,
                )
                extracted_data.append(data)

        return extracted_data


class CSVDataParser:
    """Parses CSV content."""

    def parse_csv_url(
        self, content: bytes, url: str, encoding: str = "utf-8"
    ) -> Optional[ExtractedData]:
        """Parse CSV bytes into an ExtractedData, or None on failure."""
        try:
            text = content.decode(encoding)

            df = pd.read_csv(StringIO(text))

            df = df.dropna(how="all")
            df.columns = [str(col).strip() for col in df.columns]

            return ExtractedData(
                source_url=url,
                data_type="csv",
                columns=df.columns.tolist(),
                rows=df.values.tolist(),
                metadata={
                    "shape": df.shape,
                    "dtypes": df.dtypes.astype(str).to_dict(),
                    "encoding": encoding,
                },
                extraction_method="csv_parser",
                confidence_score=0.95,
            )

        except Exception as e:
            logger.error(f"Failed to parse CSV from {url}: {str(e)}")
            return None


class JSONDataParser:
    """Parses JSON content into tabular form."""

    def parse_json(self, content: bytes, url: str) -> Optional[ExtractedData]:
        """Parse JSON bytes into an ExtractedData, or None on failure."""
        try:
            data = json.loads(content.decode("utf-8"))

            if isinstance(data, list) and data and isinstance(data[0], dict):
                # An array of objects, the common API response shape.
                df = pd.DataFrame(data)
                return ExtractedData(
                    source_url=url,
                    data_type="json_array",
                    columns=df.columns.tolist(),
                    rows=df.values.tolist(),
                    metadata={"original_length": len(data)},
                    extraction_method="json_parser",
                    confidence_score=0.95,
                )

            elif isinstance(data, dict):
                # The first list-of-records value under any key.
                for key, value in data.items():
                    if isinstance(value, list) and value:
                        if isinstance(value[0], (dict, list)):
                            df = pd.DataFrame(value)
                            return ExtractedData(
                                source_url=url,
                                data_type="json_nested",
                                columns=df.columns.tolist(),
                                rows=df.values.tolist(),
                                metadata={"data_key": key},
                                extraction_method="json_parser",
                                confidence_score=0.9,
                            )

                # Parallel arrays of equal length, such as {"dates": [...], "values": [...]}.
                keys = list(data.keys())
                if len(keys) >= 2 and all(isinstance(data[k], list) for k in keys):
                    first_key = keys[0]
                    if len(set(len(data[k]) for k in keys)) == 1:
                        rows = []
                        for i in range(len(data[first_key])):
                            row = [data[k][i] for k in keys]
                            rows.append(row)

                        return ExtractedData(
                            source_url=url,
                            data_type="json_parallel_arrays",
                            columns=keys,
                            rows=rows,
                            metadata={"structure": "parallel_arrays"},
                            extraction_method="json_parser",
                            confidence_score=0.85,
                        )

            # Fallback: flatten whatever shape remains.
            flattened = pd.json_normalize(data)
            return ExtractedData(
                source_url=url,
                data_type="json_flattened",
                columns=flattened.columns.tolist(),
                rows=flattened.values.tolist(),
                metadata={"structure": "flattened"},
                extraction_method="json_parser",
                confidence_score=0.8,
            )

        except Exception as e:
            logger.error(f"Failed to parse JSON from {url}: {str(e)}")
            return None


class LLMDataExtractor:
    """Uses the LLM to extract structured data from unstructured text."""

    def __init__(self, llm: AbstractChatModel):
        self.llm = llm

    def extract_from_text(
        self, text: str, context: str, url: str
    ) -> Optional[ExtractedData]:
        """Ask the LLM for columns and rows found in the text, or None on failure.

        The text is untrusted page or document content and the context is
        search-result text; both are bounded (limits.extraction) before they
        enter the prompt, and the same bounded context is kept in metadata.
        """
        text = _prompt_text(text)
        context = _prompt_context(context)
        prompt = f"""
You are a data extraction expert. Analyze the following text and extract structured data.

Context about what we're looking for: {context}

Instructions:
1. Identify what type of data is present (time series, categorical, numerical, etc.)
2. Extract the actual data values, not descriptions
3. Create appropriate column names based on the data you find
4. Output ONLY valid JSON with 'columns' and 'rows' fields
5. Include units in column names when applicable (e.g., 'temperature_celsius', 'price_usd')

Examples of good extraction:
- Time series: columns=['date', 'value', 'unit'], rows=[['2020', '15.2', 'C'], ...]
- Comparison data: columns=['item', 'metric1', 'metric2'], rows=[['A', '10', '20'], ...]
- Single metrics: columns=['metric', 'value', 'unit'], rows=[['speed', '100', 'mph'], ...]

Text to analyze:
{text}

Output JSON:
"""

        try:
            response = self.llm.chat([Message(role="system", content=prompt)])
            response = _strip_code_fences(response)
            data = json.loads(response)

            if "columns" not in data or "rows" not in data:
                logger.error("LLM response missing required fields")
                return None

            data_type = self._infer_data_type(data["columns"])

            return ExtractedData(
                source_url=url,
                data_type=data_type,
                columns=data["columns"],
                rows=data["rows"],
                metadata={
                    "context": context,
                    "text_length": len(text),
                    "inferred_type": data_type,
                },
                extraction_method="llm_extraction",
                confidence_score=0.7,
            )

        except Exception as e:
            logger.error(f"LLM extraction failed: {exception_text(e)}")
            return None

    def _infer_data_type(self, columns: List[str]) -> str:
        """Infer the type of data from the column names."""
        columns_lower = [col.lower() for col in columns]

        if any(
            term in " ".join(columns_lower)
            for term in ["date", "time", "year", "month"]
        ):
            return "time_series"
        elif any(
            term in " ".join(columns_lower) for term in ["category", "type", "class"]
        ):
            return "categorical"
        elif any(
            term in " ".join(columns_lower)
            for term in ["price", "cost", "value", "amount"]
        ):
            return "financial"
        elif len(columns) == 2:
            return "key_value_pairs"
        else:
            return "general_data"


class WebDataExtractor(AbstractTool):
    """
    Extracts structured data from a web source, trying a chain of strategies
    (direct parse, LLM-constructed URL, linked files, LLM extraction) until
    one yields data.
    """

    name = "web_data_extractor"
    description = (
        "Extracts structured data from ANY web source. Handles APIs, downloads, "
        "forms, tables, and documents. Automatically adapts extraction strategy "
        "based on the content type and user's needs."
    )
    # Input is a free-text blob (often JSON from an upstream agent) that the
    # tool parses itself, so it takes the shared single-string schema.
    input_schema = StringInput
    output_schema = TextResult
    # Fetches over the network and calls the LLM.
    side_effect = SideEffect.EXTERNAL
    reaches_network = True
    required_capability = "network"

    def __init__(
        self,
        llm: AbstractChatModel,
        output_model: BaseModel = ExtractedData,
        *,
        security_manager: Optional[AbstractSecurityManager] = None,
        network_egress: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> None:
        self.llm = llm
        self.output_model = output_model
        if network_egress is not None:
            self.network_egress = network_egress
        self.content_fetcher = ContentFetcher(
            security_manager=security_manager,
            tool_name=self.name,
        )
        self.html_parser = HTMLDataParser()
        self.csv_parser = CSVDataParser()
        self.json_parser = JSONDataParser()
        self.llm_extractor = LLMDataExtractor(llm)
        self.api_constructor = GenericAPIConstructor(llm)
        self.date_context = DateContextMixin()

    async def acall(self, tool_input: StringInput) -> ToolOutput:
        """Extract data for the input and return the JSON results as a TextResult.

        Fetching and parsing are synchronous, so they go to a thread and the
        event loop stays free meanwhile.
        """
        return TextResult(
            result=await asyncio.to_thread(self._extract, tool_input.input)
        )

    def _extract(self, tool_input: str) -> str:
        """Run the extraction for every URL in the input and format the results as JSON."""
        try:
            input_data = self._parse_input(tool_input)

            all_extracted_data = []
            strategies_tried = []

            for url_info in input_data["urls"]:
                url = url_info["url"]
                context = url_info.get("context", input_data.get("context", ""))

                logger.info(f"Processing URL: {url}")

                extracted, strategies = self._intelligent_extract(
                    url, context, tool_input
                )

                strategies_tried.extend(strategies)

                if extracted:
                    all_extracted_data.extend(extracted)
                else:
                    strategies_tried.append(f"Failed to extract from {url}")

            return self._format_results(all_extracted_data, strategies_tried)

        except ToolInvocationError:
            raise
        except Exception as e:
            logger.error(f"WebDataExtractor error: {exception_text(e)}", exc_info=True)
            return json.dumps({"error": f"Data extraction failed: {exception_text(e)}"})

    def _parse_input(self, tool_input: str) -> Dict[str, Any]:
        """Parse the tool input, JSON or plain text, into URLs, context, and date context."""
        result = {
            "urls": [],
            "context": "",
            "original_query": "",
            "task_description": "",
        }

        try:
            data = json.loads(tool_input)

            # Search results handed on from a researcher agent.
            if "results" in data:
                result["original_query"] = data.get("query", "")

                for r in data["results"]:
                    if "url" in r:
                        cleaned_url = URLCleaner.clean_url(r["url"])
                        result["urls"].append(
                            {
                                "url": cleaned_url,
                                "title": r.get("title", ""),
                                "snippet": r.get("snippet", ""),
                                "context": f"{r.get('title', '')} - {r.get('snippet', '')}",
                            }
                        )

                result["context"] = result["original_query"]

            # Direct URL input
            elif "url" in data:
                result["urls"] = [{"url": URLCleaner.clean_url(data["url"])}]
                result["context"] = data.get("context", "")

            else:
                # JSON of another shape is treated as plain text below.
                raise json.JSONDecodeError("Not JSON", "", 0)

        except json.JSONDecodeError:
            urls = URLCleaner.extract_urls_from_text(tool_input)

            # The task description is everything that is not a URL.
            task_text = tool_input
            for url in urls:
                task_text = task_text.replace(url, "")
            task_text = task_text.strip(" -;:,.")

            result["urls"] = [{"url": url} for url in urls]
            result["task_description"] = task_text
            result["context"] = task_text
            result["original_query"] = tool_input

        date_info = self.date_context.get_current_date_context()
        result["date_context"] = date_info

        return result

    def _intelligent_extract(
        self, url: str, context: str, original_input: str
    ) -> Tuple[List[ExtractedData], List[str]]:
        """Try each extraction strategy in turn; return the data and the strategies tried."""
        strategies_tried = []

        # Strategy 1: fetch the URL and parse it directly.
        strategies_tried.append("Direct content fetch")
        content, content_type, metadata = self.content_fetcher.fetch(url)

        if not content:
            return [], strategies_tried

        initial_extract = self._extract_data(url, content, content_type, context)

        # Documentation or an interface page is not data; keep going.
        if initial_extract and self._contains_actual_data(initial_extract[0]):
            strategies_tried.append("SUCCESS: Found data in initial fetch")
            return initial_extract, strategies_tried

        # Strategy 2: let the LLM construct an API URL, download list, or form submission.
        strategies_tried.append("Analyzing content type")

        extracted_dict = {}
        if initial_extract:
            extracted_dict = {
                "columns": initial_extract[0].columns,
                "rows": initial_extract[0].rows[:10],
                "metadata": initial_extract[0].metadata,
            }

        content_analysis = self.api_constructor.analyze_and_construct_url(
            url, extracted_dict, context
        )

        logger.debug(f"Got constructed URL from LLM: {content_analysis}")

        if content_analysis:
            if "url" in content_analysis:
                strategies_tried.append(
                    f"Trying constructed URL: {content_analysis.get('explanation', '')}"
                )

                new_content, new_type, _ = self.content_fetcher.fetch(
                    content_analysis["url"]
                )
                if new_content:
                    new_extract = self._extract_data(
                        content_analysis["url"],
                        new_content,
                        new_type or "unknown",
                        context,
                    )
                    if new_extract:
                        strategies_tried.append(
                            "SUCCESS: Got data from constructed URL"
                        )
                        return new_extract, strategies_tried

            elif "download_urls" in content_analysis:
                for dl_url in content_analysis["download_urls"][:3]:
                    strategies_tried.append(f"Trying download: {dl_url}")
                    dl_content, dl_type, _ = self.content_fetcher.fetch(dl_url)
                    if dl_content:
                        dl_extract = self._extract_data(
                            dl_url, dl_content, dl_type or "", context
                        )
                        if dl_extract and self._contains_actual_data(dl_extract[0]):
                            strategies_tried.append("SUCCESS: Got data from download")
                            return dl_extract, strategies_tried

        # Strategy 3: follow links in the page that look like data files.
        if content:
            strategies_tried.append("Searching for data links in page")
            html_content = content.decode("utf-8", errors="ignore")
            data_links = self._find_potential_data_links(html_content, url)

            for link_info in data_links[:5]:
                strategies_tried.append(
                    f"Trying potential data link: {link_info['text']}"
                )
                link_content, link_type, _ = self.content_fetcher.fetch(
                    link_info["url"]
                )
                if link_content:
                    link_extract = self._extract_data(
                        link_info["url"], link_content, link_type or "", context
                    )
                    if link_extract and self._contains_actual_data(link_extract[0]):
                        strategies_tried.append("SUCCESS: Found data in linked file")
                        return link_extract, strategies_tried

        # Strategy 4: ask the LLM to extract whatever data the page holds.
        if content and (
            not initial_extract or not self._contains_actual_data(initial_extract[0])
        ):
            strategies_tried.append("Using LLM to extract any available data")
            html_content = content.decode("utf-8", errors="ignore")
            llm_extract = self._llm_extract_any_data(html_content, url, context)
            if llm_extract:
                strategies_tried.append("SUCCESS: LLM extracted data from page")
                return [llm_extract], strategies_tried

        # Return whatever was found, even if it is only documentation.
        strategies_tried.append("Returning best available content")
        return initial_extract or [], strategies_tried

    def _extract_data(
        self, url: str, content: bytes, content_type: str, context: str
    ) -> List[ExtractedData]:
        """Route content to the parser for its content type."""
        extracted_data = []

        if "csv" in content_type or url.endswith(".csv"):
            data = self.csv_parser.parse_csv_url(content, url)
            if data:
                extracted_data.append(data)

        elif "json" in content_type or url.endswith(".json"):
            data = self.json_parser.parse_json(content, url)
            if data:
                extracted_data.append(data)

        elif (
            "html" in content_type
            or url.endswith(".html")
            or "text/html" in content_type
        ):
            html = content.decode("utf-8", errors="ignore")

            # Tables first, as the most structured source.
            tables = self.html_parser.extract_tables(html, url)
            extracted_data.extend(tables)

            lists = self.html_parser.extract_structured_lists(html, url)
            extracted_data.extend(lists)

            # With no structured data, fall back to the LLM over the page text.
            if not extracted_data:
                soup = BeautifulSoup(html, "html.parser")

                for script in soup(["script", "style"]):
                    script.decompose()

                text = soup.get_text(separator=" ", strip=True)

                llm_data = self.llm_extractor.extract_from_text(text, context, url)
                if llm_data:
                    extracted_data.append(llm_data)

        elif "pdf" in content_type or url.endswith(".pdf"):
            extracted_data.extend(self._extract_from_pdf(content, url, context))

        elif (
            any(url.endswith(ext) for ext in [".xlsx", ".xls"])
            or "spreadsheet" in content_type
        ):
            extracted_data.extend(self._extract_from_excel(content, url))

        return extracted_data

    def _extract_from_pdf(
        self, content: bytes, url: str, context: str
    ) -> List[ExtractedData]:
        """Extract the PDF text and hand it to the LLM extractor."""
        extracted_data = []

        try:
            pdf_file = BytesIO(content)
            pdf_reader = PyPDF2.PdfReader(pdf_file)

            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"

            if text.strip():
                llm_data = self.llm_extractor.extract_from_text(text, context, url)
                if llm_data:
                    llm_data.metadata["source_type"] = "pdf"
                    llm_data.metadata["page_count"] = len(pdf_reader.pages)
                    extracted_data.append(llm_data)

        except Exception as e:
            logger.error(f"PDF extraction failed for {url}: {str(e)}")

        return extracted_data

    def _extract_from_excel(self, content: bytes, url: str) -> List[ExtractedData]:
        """Extract every non-empty sheet of an Excel workbook."""
        extracted_data = []

        try:
            excel_file = BytesIO(content)
            excel_data = pd.read_excel(excel_file, sheet_name=None)

            for sheet_name, df in excel_data.items():
                if not df.empty:
                    data = ExtractedData(
                        source_url=url,
                        data_type="excel_sheet",
                        columns=df.columns.tolist(),
                        rows=df.values.tolist(),
                        metadata={
                            "sheet_name": sheet_name,
                            "shape": df.shape,
                            "source_type": "excel",
                        },
                        extraction_method="excel_parser",
                        confidence_score=0.95,
                    )
                    extracted_data.append(data)

        except Exception as e:
            logger.error(f"Excel extraction failed for {url}: {str(e)}")

        return extracted_data

    def _contains_actual_data(self, extracted: ExtractedData) -> bool:
        """Heuristic: does this look like data values rather than parameter documentation?"""

        if not extracted.rows:
            return False

        doc_indicators = [
            "parameter",
            "description",
            "type",
            "format",
            "example",
            "required",
            "optional",
            "accepted",
            "values",
            "api",
        ]

        if extracted.columns:
            columns_lower = [str(col).lower() for col in extracted.columns]

            # Mostly documentation-flavored column names means a parameter table.
            doc_column_count = sum(
                1
                for col in columns_lower
                for indicator in doc_indicators
                if indicator in col
            )

            if doc_column_count >= len(columns_lower) / 2:
                return False

        # A good share of numeric values indicates real data.
        numeric_values = 0
        total_values = 0
        for row in extracted.rows[:10]:
            for value in row:
                total_values += 1
                try:
                    float(str(value))
                    numeric_values += 1
                except Exception:
                    pass

        if total_values > 0 and numeric_values > total_values * 0.3:
            return True

        if extracted.data_type in [
            "time_series",
            "financial",
            "statistical",
            "csv",
            "excel_sheet",
        ]:
            return True

        if extracted.rows:
            first_row = extracted.rows[0]
            if any(isinstance(val, (int, float)) for val in first_row):
                return True

            # Date-like values also indicate data.
            for val in first_row:
                try:
                    pd.to_datetime(str(val))
                    return True
                except Exception:
                    pass

        return False

    def _find_potential_data_links(
        self, html: str, base_url: str
    ) -> List[Dict[str, str]]:
        """Find links, forms, and iframes on the page that might lead to data."""

        soup = BeautifulSoup(html, "html.parser")
        potential_links = []

        data_keywords = [
            "download",
            "export",
            "csv",
            "json",
            "excel",
            "data",
            "dataset",
            "file",
            "raw",
            "bulk",
            "api",
            "feed",
            "stream",
            "report",
            "xlsx",
            "get",
            "fetch",
            "retrieve",
            "access",
        ]

        for element in soup.find_all(["a", "button"]):
            href = element.get("href", "")
            text = element.get_text().strip().lower()
            onclick = element.get("onclick", "").lower()
            title = element.get("title", "").lower()

            combined_text = f"{text} {href.lower()} {onclick} {title}"
            if any(keyword in combined_text for keyword in data_keywords):
                if (
                    href
                    and not href.startswith("#")
                    and not href.startswith("javascript:")
                ):
                    full_url = urljoin(base_url, href)
                    potential_links.append(
                        {"url": full_url, "text": element.get_text().strip()}
                    )

        for element in soup.find_all(attrs={"data-url": True}):
            data_url = element.get("data-url")
            if data_url:
                potential_links.append(
                    {
                        "url": urljoin(base_url, data_url),
                        "text": element.get_text().strip() or "Data Link",
                    }
                )

        # Forms whose action looks like a data endpoint.
        for form in soup.find_all("form"):
            action = form.get("action", "")
            if action and any(
                keyword in action.lower() for keyword in ["data", "download", "export"]
            ):
                potential_links.append(
                    {
                        "url": urljoin(base_url, action),
                        "text": "Form submission endpoint",
                    }
                )

        # Iframes that embed a chart, table, or dashboard.
        for iframe in soup.find_all("iframe"):
            src = iframe.get("src")
            if src and any(
                keyword in src.lower()
                for keyword in ["data", "chart", "table", "dashboard"]
            ):
                potential_links.append(
                    {"url": urljoin(base_url, src), "text": "Embedded Data Frame"}
                )

        seen = set()
        unique_links = []
        for link in potential_links:
            if link["url"] not in seen:
                seen.add(link["url"])
                unique_links.append(link)

        return unique_links[:10]

    def _llm_extract_any_data(
        self, html: str, url: str, context: str
    ) -> Optional[ExtractedData]:
        """Ask the LLM to extract any data present in the page text, or None."""

        soup = BeautifulSoup(html, "html.parser")

        for script in soup(["script", "style"]):
            script.decompose()

        text = soup.get_text(separator=" ", strip=True)
        # Both strings are untrusted (page content, search-result text) and
        # are bounded by limits.extraction before they enter the prompt.
        text = _prompt_text(text)
        context = _prompt_context(context)

        prompt = f"""
Extract any structured data from this webpage based on the user's request.

User's Request: {context}

Webpage Content:
{text}

Instructions:
1. Look for ANY data values, not just documentation
2. Common patterns: tables, lists, statistics, measurements, prices, dates, etc.
3. If you find parameter documentation instead of data, look for example values or sample data
4. Create appropriate column names based on the data you find

Output ONLY valid JSON with:
{{
    "columns": ["col1", "col2", ...],
    "rows": [[val1, val2, ...], ...],
    "data_type": "what kind of data this is"
}}

If no actual data is found, return:
{{
    "columns": [],
    "rows": [],
    "data_type": "no_data_found"
}}
"""

        try:
            response = self.llm.chat([Message(role="system", content=prompt)])

            if response.strip().startswith("```json"):
                response = response.strip()[7:-3]
            elif response.strip().startswith("```"):
                response = response.strip()[3:-3]

            data = json.loads(response)

            if data.get("rows") and data.get("data_type") != "no_data_found":
                return ExtractedData(
                    source_url=url,
                    data_type=data.get("data_type", "extracted"),
                    columns=data["columns"],
                    rows=data["rows"],
                    metadata={"extraction_context": context},
                    extraction_method="llm_intelligent_extraction",
                    confidence_score=0.7,
                )
        except Exception as e:
            logger.error(f"LLM extraction failed: {exception_text(e)}")

        return None

    def _format_results(
        self, extracted_data: List[ExtractedData], strategies: List[str]
    ) -> str:
        """Build the JSON result: data, documentation, strategies tried, summary, and suggestions."""

        actual_data = [d for d in extracted_data if self._contains_actual_data(d)]
        documentation = [d for d in extracted_data if not self._contains_actual_data(d)]

        result = {
            "status": "success" if actual_data else "partial",
            "data_found": len(actual_data) > 0,
            "extracted_data": [],
            "documentation_found": [],
            "extraction_strategies": strategies,
            "summary": "",
        }

        for data in actual_data:
            data_dict = data.model_dump()

            if data.rows:
                data_dict["row_count"] = len(data.rows)
                data_dict["column_count"] = len(data.columns)

                # Time series data also reports its date range.
                if any(
                    "year" in col.lower() or "date" in col.lower()
                    for col in data.columns
                ):
                    data_dict["metadata"]["data_range"] = self._get_date_range(data)

            result["extracted_data"].append(data_dict)

        if not actual_data and documentation:
            for doc in documentation:
                doc_dict = doc.model_dump()
                doc_dict["row_count"] = len(doc.rows)
                doc_dict["column_count"] = len(doc.columns)
                result["documentation_found"].append(doc_dict)

        result["summary"] = self._generate_summary(
            actual_data, documentation, strategies
        )

        if not actual_data and documentation:
            result["suggestions"] = [
                "Try searching for direct download links (CSV, JSON, Excel)",
                "Look for 'export' or 'download' buttons on the webpage",
                "Search for API documentation with example endpoints",
                "Try adding 'filetype:csv' or 'filetype:json' to your search",
            ]

        # ensure_ascii is load-bearing: the extracted_data carries untrusted
        # scraped text, and escaping every control and non-ASCII character to
        # inert \\uXXXX is what keeps an invisible or newline character in a
        # scraped cell from smuggling a hidden payload or a forged line into
        # the observation.
        return json.dumps(result, indent=2, ensure_ascii=True)

    def _generate_summary(
        self,
        data: List[ExtractedData],
        docs: List[ExtractedData],
        strategies: List[str],
    ) -> str:
        """Summarize what was found in one sentence."""

        successful_strategies = [s for s in strategies if "SUCCESS" in s]

        if data:
            total_rows = sum(len(d.rows) for d in data)
            data_types = list(set(d.data_type for d in data))
            return (
                f"Successfully extracted {len(data)} datasets with {total_rows} total rows. "
                f"Data types: {', '.join(data_types)}. "
                f"Successful strategy: {successful_strategies[-1] if successful_strategies else 'Direct extraction'}"
            )
        elif docs:
            return (
                f"Found API documentation or parameter tables but no actual data values. "
                f"The source may require specific API parameters or authentication. "
                f"Tried {len(strategies)} strategies including: {', '.join(strategies[:3])}"
            )
        else:
            return f"No data or documentation found at the provided URL. Strategies attempted: {len(strategies)}"

    def _get_date_range(self, data: ExtractedData) -> Dict[str, Any]:
        """The start, end, and count of the first date or year column."""
        date_col_idx = None
        for i, col in enumerate(data.columns):
            if "year" in col.lower() or "date" in col.lower():
                date_col_idx = i
                break

        if date_col_idx is not None and data.rows:
            dates = [row[date_col_idx] for row in data.rows if row[date_col_idx]]
            if dates:
                return {"start": min(dates), "end": max(dates), "count": len(dates)}

        return {}


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        # Drop the opening fence line, which may carry a language tag.
        parts = s.split("\n", 1)
        s = parts[1] if len(parts) > 1 else ""
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()
