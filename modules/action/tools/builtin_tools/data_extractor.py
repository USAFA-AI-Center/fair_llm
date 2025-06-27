import json
import logging
import re
import requests
from typing import List, Dict, Any, Optional, Union, Tuple
from pydantic import BaseModel, Field, ValidationError
from bs4 import BeautifulSoup
import pandas as pd
from io import StringIO, BytesIO
from urllib.parse import urlparse, urljoin
from datetime import datetime
import PyPDF2

from core.interfaces.llm import AbstractChatModel
from core.interfaces.tools import AbstractTool
from fairlib import Message

logger = logging.getLogger(__name__)


class ExtractedData(BaseModel):
    """Standard format for extracted data"""
    source_url: str = Field(..., description="URL where data was extracted from")
    data_type: str = Field(..., description="Type of data (table, time_series, etc.)")
    columns: List[str] = Field(..., description="Column names of the extracted data")
    rows: List[List[Any]] = Field(..., description="Rows of data as lists of values")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    extraction_method: str = Field(..., description="Method used to extract data")
    confidence_score: float = Field(default=1.0, description="Confidence in extraction quality")


class ContentFetcher:
    """Fetches content from URLs with proper error handling"""
    
    def __init__(self, timeout: int = 15, max_size: int = 10 * 1024 * 1024):  # 10MB max
        self.timeout = timeout
        self.max_size = max_size
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def fetch(self, url: str) -> Tuple[Optional[bytes], Optional[str], Dict[str, Any]]:
        """
        Fetch content from URL
        Returns: (content_bytes, content_type, metadata)
        """
        try:
            response = self.session.get(url, timeout=self.timeout, stream=True)
            response.raise_for_status()
            
            # Check content size
            content_length = response.headers.get('Content-Length')
            if content_length and int(content_length) > self.max_size:
                raise ValueError(f"Content too large: {content_length} bytes")
            
            # Read content in chunks to respect max_size
            content = BytesIO()
            size = 0
            for chunk in response.iter_content(chunk_size=8192):
                size += len(chunk)
                if size > self.max_size:
                    raise ValueError(f"Content too large: >{self.max_size} bytes")
                content.write(chunk)
            
            content_bytes = content.getvalue()
            content_type = response.headers.get('Content-Type', '').lower()
            
            metadata = {
                'status_code': response.status_code,
                'headers': dict(response.headers),
                'encoding': response.encoding,
                'url': response.url
            }
            
            return content_bytes, content_type, metadata
            
        except Exception as e:
            logger.error(f"Failed to fetch {url}: {str(e)}")
            return None, None, {'error': str(e)}


class HTMLDataParser:
    """Extracts structured data from HTML pages"""
    
    def extract_tables(self, html: str, url: str) -> List[ExtractedData]:
        """Extract all tables from HTML"""
        soup = BeautifulSoup(html, 'html.parser')
        extracted_data = []
        
        # Find all tables
        tables = soup.find_all('table')
        for i, table in enumerate(tables):
            try:
                # Use pandas to parse HTML table
                df = pd.read_html(str(table))[0]
                
                # Clean column names
                if df.columns.nlevels > 1:
                    df.columns = [' '.join(col).strip() for col in df.columns.values]
                else:
                    df.columns = [str(col).strip() for col in df.columns]
                
                # Convert to our format
                extracted = ExtractedData(
                    source_url=url,
                    data_type="table",
                    columns=df.columns.tolist(),
                    rows=df.values.tolist(),
                    metadata={
                        'table_index': i,
                        'shape': df.shape,
                        'extraction_time': datetime.now().isoformat()
                    },
                    extraction_method="html_table_parser",
                    confidence_score=0.9
                )
                extracted_data.append(extracted)
                
            except Exception as e:
                logger.warning(f"Failed to parse table {i} from {url}: {e}")
        
        return extracted_data
    
    def extract_structured_lists(self, html: str, url: str) -> List[ExtractedData]:
        """Extract structured data from lists and definition lists"""
        soup = BeautifulSoup(html, 'html.parser')
        extracted_data = []
        
        # Look for definition lists (often used for key-value data)
        for dl in soup.find_all('dl'):
            terms = [dt.get_text(strip=True) for dt in dl.find_all('dt')]
            definitions = [dd.get_text(strip=True) for dd in dl.find_all('dd')]
            
            if terms and definitions:
                data = ExtractedData(
                    source_url=url,
                    data_type="definition_list",
                    columns=["term", "definition"],
                    rows=[[t, d] for t, d in zip(terms, definitions)],
                    metadata={'list_type': 'dl'},
                    extraction_method="html_list_parser",
                    confidence_score=0.8
                )
                extracted_data.append(data)
        
        return extracted_data


class CSVDataParser:
    """Handles CSV data from URLs or embedded in pages"""
    
    def parse_csv_url(self, content: bytes, url: str, encoding: str = 'utf-8') -> Optional[ExtractedData]:
        """Parse CSV content"""
        try:
            # Try to decode content
            text = content.decode(encoding)
            
            # Use pandas to parse CSV
            df = pd.read_csv(StringIO(text))
            
            # Handle common CSV issues
            df = df.dropna(how='all')  # Remove empty rows
            df.columns = [str(col).strip() for col in df.columns]  # Clean column names
            
            return ExtractedData(
                source_url=url,
                data_type="csv",
                columns=df.columns.tolist(),
                rows=df.values.tolist(),
                metadata={
                    'shape': df.shape,
                    'dtypes': df.dtypes.astype(str).to_dict(),
                    'encoding': encoding
                },
                extraction_method="csv_parser",
                confidence_score=0.95
            )
            
        except Exception as e:
            logger.error(f"Failed to parse CSV from {url}: {e}")
            return None


class JSONDataParser:
    """Handles JSON and API responses"""
    
    def parse_json(self, content: bytes, url: str) -> Optional[ExtractedData]:
        """Parse JSON content into tabular format"""
        try:
            data = json.loads(content.decode('utf-8'))
            
            # Handle different JSON structures
            if isinstance(data, list) and data and isinstance(data[0], dict):
                # Array of objects - common API response
                df = pd.DataFrame(data)
                return ExtractedData(
                    source_url=url,
                    data_type="json_array",
                    columns=df.columns.tolist(),
                    rows=df.values.tolist(),
                    metadata={'original_length': len(data)},
                    extraction_method="json_parser",
                    confidence_score=0.95
                )
            
            elif isinstance(data, dict):
                # Single object or nested structure
                # Try to find data arrays within the object
                for key, value in data.items():
                    if isinstance(value, list) and value and isinstance(value[0], (dict, list)):
                        df = pd.DataFrame(value)
                        return ExtractedData(
                            source_url=url,
                            data_type="json_nested",
                            columns=df.columns.tolist(),
                            rows=df.values.tolist(),
                            metadata={'data_key': key},
                            extraction_method="json_parser",
                            confidence_score=0.9
                        )
            
            # Fallback: flatten the JSON
            flattened = pd.json_normalize(data)
            return ExtractedData(
                source_url=url,
                data_type="json_flattened",
                columns=flattened.columns.tolist(),
                rows=flattened.values.tolist(),
                metadata={'structure': 'flattened'},
                extraction_method="json_parser",
                confidence_score=0.8
            )
            
        except Exception as e:
            logger.error(f"Failed to parse JSON from {url}: {e}")
            return None


class LLMDataExtractor:
    """Uses LLM to extract structured data from unstructured text"""
    
    def __init__(self, llm: AbstractChatModel):
        self.llm = llm
    
    def extract_from_text(self, text: str, context: str, url: str) -> Optional[ExtractedData]:
        """Use LLM to extract ANY type of structured data from text"""
        
        # Dynamically create extraction instructions based on context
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
{text[:3000]}

Output JSON:
"""
        
        try:
            response = self.llm.chat([Message(role="system", content=prompt)])
            
            # Clean response
            if response.strip().startswith("```json"):
                response = response.strip()[7:-3]
            elif response.strip().startswith("```"):
                response = response.strip()[3:-3]
            
            data = json.loads(response)
            
            # Validate the response has required fields
            if 'columns' not in data or 'rows' not in data:
                logger.error("LLM response missing required fields")
                return None
            
            # Auto-detect data type based on columns
            data_type = self._infer_data_type(data['columns'])
            
            return ExtractedData(
                source_url=url,
                data_type=data_type,
                columns=data['columns'],
                rows=data['rows'],
                metadata={
                    'context': context[:200],
                    'text_length': len(text),
                    'inferred_type': data_type
                },
                extraction_method="llm_extraction",
                confidence_score=0.7
            )
            
        except Exception as e:
            logger.error(f"LLM extraction failed: {e}")
            return None
    
    def _infer_data_type(self, columns: List[str]) -> str:
        """Infer the type of data based on column names"""
        columns_lower = [col.lower() for col in columns]
        
        # Check for common patterns
        if any(term in ' '.join(columns_lower) for term in ['date', 'time', 'year', 'month']):
            return "time_series"
        elif any(term in ' '.join(columns_lower) for term in ['category', 'type', 'class']):
            return "categorical"
        elif any(term in ' '.join(columns_lower) for term in ['price', 'cost', 'value', 'amount']):
            return "financial"
        elif len(columns) == 2:
            return "key_value_pairs"
        else:
            return "general_data"


class WebDataExtractor(AbstractTool):
    """
    Comprehensive data extractor that fetches content from URLs and extracts structured data.
    Handles multiple content types and uses appropriate parsing strategies.
    """
    
    name = "web_data_extractor"
    description = (
        "Extracts structured data from web sources. Provide either search results from web_searcher "
        "or direct URLs. Automatically handles HTML tables, CSV files, JSON APIs, and can extract "
        "data from text using patterns or LLM analysis."
    )
    
    def __init__(self, llm: AbstractChatModel, output_model: BaseModel = ExtractedData):
        self.llm = llm
        self.output_model = output_model
        self.content_fetcher = ContentFetcher()
        self.html_parser = HTMLDataParser()
        self.csv_parser = CSVDataParser()
        self.json_parser = JSONDataParser()
        self.llm_extractor = LLMDataExtractor(llm)
    
    def use(self, tool_input: str) -> str:
        """
        Extract data from web sources.
        Input can be:
        1. JSON from web_searcher tool
        2. Direct URL(s)
        3. Text description of what to extract
        """
        try:
            # Parse input
            urls_to_process = self._parse_input(tool_input)
            
            if not urls_to_process:
                return json.dumps({
                    "error": "No valid URLs found in input",
                    "suggestion": "Provide web search results or direct URLs"
                })
            
            # Process each URL
            all_extracted_data = []
            errors = []
            
            for url_info in urls_to_process:
                url = url_info['url']
                context = url_info.get('context', '')
                
                logger.info(f"Processing URL: {url}")
                
                # Fetch content
                content, content_type, metadata = self.content_fetcher.fetch(url)
                
                if content is None:
                    errors.append(f"Failed to fetch {url}: {metadata.get('error', 'Unknown error')}")
                    continue
                
                # Extract data based on content type
                extracted = self._extract_data(url, content, content_type, context)
                
                if extracted:
                    all_extracted_data.extend(extracted)
                else:
                    errors.append(f"No data extracted from {url}")
            
            # Combine and return results
            return self._format_results(all_extracted_data, errors)
            
        except Exception as e:
            logger.error(f"WebDataExtractor error: {e}", exc_info=True)
            return json.dumps({
                "error": f"Data extraction failed: {str(e)}"
            })
    
    def _parse_input(self, tool_input: str) -> List[Dict[str, Any]]:
        """Parse input to extract URLs and context"""
        urls_to_process = []
        
        try:
            # Try parsing as JSON (from web_searcher)
            data = json.loads(tool_input)
            
            if 'results' in data:
                # Web search results
                for result in data['results']:
                    if 'url' in result:
                        urls_to_process.append({
                            'url': result['url'],
                            'context': f"{result.get('title', '')} {result.get('snippet', '')}"
                        })
            
            elif 'url' in data:
                # Direct URL in JSON
                urls_to_process.append(data)
                
        except json.JSONDecodeError:
            # Try to extract URLs from plain text
            url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
            urls = re.findall(url_pattern, tool_input)
            for url in urls:
                urls_to_process.append({'url': url, 'context': tool_input})
        
        return urls_to_process
    
    def _extract_data(self, url: str, content: bytes, content_type: str, context: str) -> List[ExtractedData]:
        """Extract data based on content type - GENERAL PURPOSE"""
        extracted_data = []
        
        # Route based on content type
        if 'csv' in content_type or url.endswith('.csv'):
            data = self.csv_parser.parse_csv_url(content, url)
            if data:
                extracted_data.append(data)
        
        elif 'json' in content_type or url.endswith('.json'):
            data = self.json_parser.parse_json(content, url)
            if data:
                extracted_data.append(data)
        
        elif 'html' in content_type or url.endswith('.html') or 'text/html' in content_type:
            html = content.decode('utf-8', errors='ignore')
            
            # Try to extract tables first (most structured)
            tables = self.html_parser.extract_tables(html, url)
            extracted_data.extend(tables)
            
            # Also try structured lists
            lists = self.html_parser.extract_structured_lists(html, url)
            extracted_data.extend(lists)
            
            # If no structured data found, use LLM to intelligently extract
            if not extracted_data:
                soup = BeautifulSoup(html, 'html.parser')
                
                # Remove script and style elements
                for script in soup(["script", "style"]):
                    script.decompose()
                
                text = soup.get_text(separator=' ', strip=True)
                
                # Let LLM figure out what data to extract based on context
                llm_data = self.llm_extractor.extract_from_text(
                    text, # set limit here if exceeding input size
                    context,
                    url
                )
                if llm_data:
                    extracted_data.append(llm_data)
        
        # Handle PDF files
        elif 'pdf' in content_type or url.endswith('.pdf'):
            extracted_data.extend(self._extract_from_pdf(content, url, context))
        
        # Handle Excel files
        elif any(url.endswith(ext) for ext in ['.xlsx', '.xls']) or 'spreadsheet' in content_type:
            extracted_data.extend(self._extract_from_excel(content, url))
        
        return extracted_data
    
    def _extract_from_pdf(self, content: bytes, url: str, context: str) -> List[ExtractedData]:
        """Extract data from PDF files"""
        extracted_data = []
        
        try:
            pdf_file = BytesIO(content)
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            
            # Extract text from all pages
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            
            # Use LLM to extract structured data
            if text.strip():
                llm_data = self.llm_extractor.extract_from_text(
                    text, # change here if LLM cannot handle input size
                    context,
                    url
                )
                if llm_data:
                    llm_data.metadata['source_type'] = 'pdf'
                    llm_data.metadata['page_count'] = len(pdf_reader.pages)
                    extracted_data.append(llm_data)
                    
        except Exception as e:
            logger.error(f"PDF extraction failed for {url}: {e}")
        
        return extracted_data
    
    def _extract_from_excel(self, content: bytes, url: str) -> List[ExtractedData]:
        """Extract data from Excel files"""
        extracted_data = []
        
        try:
            # Read Excel file
            excel_file = BytesIO(content)
            excel_data = pd.read_excel(excel_file, sheet_name=None)
            
            # Process each sheet
            for sheet_name, df in excel_data.items():
                if not df.empty:
                    data = ExtractedData(
                        source_url=url,
                        data_type="excel_sheet",
                        columns=df.columns.tolist(),
                        rows=df.values.tolist(),
                        metadata={
                            'sheet_name': sheet_name,
                            'shape': df.shape,
                            'source_type': 'excel'
                        },
                        extraction_method="excel_parser",
                        confidence_score=0.95
                    )
                    extracted_data.append(data)
                    
        except Exception as e:
            logger.error(f"Excel extraction failed for {url}: {e}")
        
        return extracted_data
    
    def _format_results(self, extracted_data: List[ExtractedData], errors: List[str]) -> str:
        """Format extraction results for the agent"""
        
        if not extracted_data and errors:
            return json.dumps({
                "status": "failed",
                "errors": errors
            })
        
        # Convert to dictionaries and combine similar data
        results = {
            "status": "success",
            "extracted_data": [],
            "summary": "",
            "errors": errors if errors else []
        }
        
        for data in extracted_data:
            data_dict = data.model_dump()
            
            # Add data quality indicators
            if data.rows:
                data_dict['row_count'] = len(data.rows)
                data_dict['column_count'] = len(data.columns)
                
                # For time series data, add range info
                if any('year' in col.lower() or 'date' in col.lower() for col in data.columns):
                    data_dict['metadata']['data_range'] = self._get_date_range(data)
            
            results['extracted_data'].append(data_dict)
        
        # Generate summary
        total_rows = sum(len(d.rows) for d in extracted_data)
        results['summary'] = (
            f"Successfully extracted {len(extracted_data)} datasets with {total_rows} total rows. "
            f"Methods used: {', '.join(set(d.extraction_method for d in extracted_data))}"
        )
        
        return json.dumps(results, indent=2)
    
    def _get_date_range(self, data: ExtractedData) -> Dict[str, Any]:
        """Extract date range from data"""
        # Find date/year column
        date_col_idx = None
        for i, col in enumerate(data.columns):
            if 'year' in col.lower() or 'date' in col.lower():
                date_col_idx = i
                break
        
        if date_col_idx is not None and data.rows:
            dates = [row[date_col_idx] for row in data.rows if row[date_col_idx]]
            if dates:
                return {
                    'start': min(dates),
                    'end': max(dates),
                    'count': len(dates)
                }
        
        return {}