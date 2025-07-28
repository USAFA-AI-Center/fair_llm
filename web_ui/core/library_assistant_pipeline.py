"""
Library Assistant Pipeline for FAIR_LLM
Using clean vector store manager without Streamlit dependencies
"""

import logging
import json
import os
import traceback
from typing import Union, Generator, Iterator, List, Dict, Any, Optional, Tuple
from datetime import datetime
import asyncio
from pathlib import Path

logger = logging.getLogger(__name__)

from web_ui.core.base_pipeline import BasePipeline
from web_ui.config.pipeline_config import PipelineConfig

# Import the document processing and vector store components
try:
    # Import document processor class
    from utils.document_processor import DocumentProcessor
    
    # Import vector store manager
    from utils.vector_store_manager import VectorStoreManager
    
    # Import RAG configuration from llm_config
    from core.llm_config import (
        EMBEDDING_MODEL_NAME,
        CROSS_ENCODER_MODEL_NAME,
        MAX_SEMANTIC_CHUNK_CHARS,
        RETRIEVAL_DEFAULT_TOP_K,
        FILES_DIRECTORY,
        FAISS_STORE_DIR,
        SUPPORTED_EXTENSIONS,
        CHART_KEYWORDS,
        RETRIEVAL_POOL_MULTIPLIER,
        MAX_INITIAL_RETRIEVAL_DOCS,
        # LLM models
        FINAL_MODEL,
        ERROR_CHECK_MODEL,
        DEEPSEEK_32B_MODEL,
        EXTRACT_AGENT,
        JSON_AGENT
    )
    
    logger.info("Successfully imported document processor, vector store manager, and llm_config")
    RAG_COMPONENTS_AVAILABLE = True
    
except ImportError as e:
    RAG_COMPONENTS_AVAILABLE = False
    logger.warning(f"RAG components not available: {e}")
    logger.error(f"Import error details: {traceback.format_exc()}")


class LibraryAssistantPipeline(BasePipeline):
    """
    FAIR Library Assistant with integrated RAG, file processing, and visualization
    """
    
    def __init__(self, config: PipelineConfig):
        super().__init__(config)
        self.name = "FAIR Library Assistant Pipeline"
        self.description = "AI-powered library assistant for FAIR with document search and analysis"
        
        # Initialize vector store manager with configuration
        self.vector_store = None
        self.document_processor = None
        
        if RAG_COMPONENTS_AVAILABLE:
            # Common configuration for both components
            # Note: We're NOT passing config values here since they'll use llm_config defaults
            base_config = {
                "enable_ocr": True,  # This is a runtime option, not in llm_config
                "ocr_dpi": 200      # This is a runtime option, not in llm_config
            }
            
            # Initialize document processor
            self.document_processor = DocumentProcessor(base_config)
            
            # Initialize vector store
            self.vector_store = VectorStoreManager(base_config)
        
        # Cache for performance
        self.query_cache = {}
        self.max_cache_size = 100
        
        # Configuration from llm_config (imported at module level)
        self.rag_config = {
            "chunk_size": MAX_SEMANTIC_CHUNK_CHARS,
            "top_k": RETRIEVAL_DEFAULT_TOP_K,
            "supported_extensions": SUPPORTED_EXTENSIONS,
            "chart_keywords": CHART_KEYWORDS,
        }
        
        # Store LLM model names from llm_config
        self.llm_models = {
            "final_model": FINAL_MODEL,
            "error_check_model": ERROR_CHECK_MODEL,
            "chart_model": DEEPSEEK_32B_MODEL,
            "extract_agent": EXTRACT_AGENT,
            "json_agent": JSON_AGENT
        }
        
        # Ensure directories exist
        if RAG_COMPONENTS_AVAILABLE and self.document_processor:
            self.document_processor.ensure_files_directory()
            os.makedirs(FAISS_STORE_DIR, exist_ok=True)
    
    async def startup(self):
        """Initialize all pipeline components"""
        logger.info(f"Starting up {self.name}...")
        
        if not RAG_COMPONENTS_AVAILABLE:
            logger.error("RAG components not available. Pipeline will run in limited mode.")
            return
        
        try:
            # Load or build FAISS index
            logger.info("Loading or building FAISS index...")
            
            # Create a progress callback for logging
            def progress_callback(progress: float, status: str):
                logger.info(f"Index loading progress: {progress*100:.1f}% - {status}")
            
            success = self.vector_store.load_or_build_index(progress_callback)
            
            if success:
                stats = self.vector_store.get_index_stats()
                logger.info(f"Vector store ready: {stats}")
            else:
                logger.warning("Failed to load or build index. RAG features will be limited.")
            
            logger.info(f"{self.name} started successfully")
            
        except Exception as e:
            logger.error(f"Error during startup: {e}\n{traceback.format_exc()}")
            raise
    
    async def shutdown(self):
        """Cleanup all pipeline resources"""
        logger.info(f"Shutting down {self.name}...")
        
        # Clear vector store resources
        if self.vector_store:
            # The vector store manager handles GPU cleanup internally
            pass
        
        # Clear caches
        self.query_cache.clear()
        
        logger.info(f"{self.name} shutdown complete")
    
    def process_request(
        self, 
        user_message: str, 
        model_id: str, 
        messages: List[dict], 
        body: dict
    ) -> Union[str, Generator, Iterator]:
        """
        Process library-related requests with RAG-enhanced responses
        """
        try:
            # Extract model variant from model_id
            variant = self._get_model_variant(model_id)
            
            # Check for admin commands
            if user_message.lower().startswith("/rebuild"):
                return self._handle_rebuild_index()
            elif user_message.lower().startswith("/stats"):
                return self._handle_stats_request()
            elif user_message.lower().startswith("/clear"):
                return self._handle_clear_index()
            elif user_message.lower().startswith("/debug"):
                return self._handle_debug_request()
            
            # Check for file uploads
            uploaded_files = self._extract_uploaded_files(body)
            if uploaded_files:
                return self._handle_file_uploads(uploaded_files)
            
            # Quick mode vs full RAG mode
            if variant == "fast":
                return self._handle_fast_mode(user_message)
            
            # Check if this is a charting request
            is_chart_request = any(keyword in user_message.lower() for keyword in self.rag_config["chart_keywords"])
            
            # Check cache first
            cache_key = f"{user_message}:{model_id}"
            if cache_key in self.query_cache and not is_chart_request:
                logger.info(f"Returning cached response for: {user_message[:50]}...")
                return self.query_cache[cache_key]
            
            # Retrieve relevant context using vector store
            context_docs, context_sources, scores = self._retrieve_relevant_context(user_message)
            
            # Analyze query intent
            intent = self._analyze_query_intent(user_message, messages)
            
            # Generate response based on intent and context
            response = self._generate_response(
                user_message, 
                intent, 
                context_docs, 
                context_sources, 
                scores,
                is_chart_request
            )
            
            # Cache the result (except for chart requests)
            if not is_chart_request:
                self.query_cache[cache_key] = response
                if len(self.query_cache) > self.max_cache_size:
                    # Remove oldest entry
                    oldest_key = next(iter(self.query_cache))
                    del self.query_cache[oldest_key]
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing request: {e}\n{traceback.format_exc()}")
            return self._generate_error_response(e)
    
    async def update_configuration(self, new_config: PipelineConfig):
        """Update pipeline configuration dynamically"""
        self.config = new_config
        
        # Note: RAG configuration comes from llm_config and is not dynamically updated
        # Only OpenWebUI-specific settings from PipelineConfig are updated
        
        logger.info(f"{self.name} configuration updated")
    
    def get_capabilities(self) -> List[str]:
        """Return comprehensive list of pipeline capabilities"""
        base_capabilities = [
            "document_search",
            "semantic_search",
            "citation_management",
            "research_assistance",
            "summary_generation"
        ]
        
        if RAG_COMPONENTS_AVAILABLE and self.vector_store:
            base_capabilities.extend([
                "file_upload_processing",
                "pdf_analysis",
                "ocr_extraction",
                "excel_processing",
                "powerpoint_analysis"
            ])
        
        return base_capabilities
    
    def get_health_status(self) -> Dict[str, Any]:
        """Return detailed health status"""
        if self.vector_store:
            stats = self.vector_store.get_index_stats()
            num_docs = stats["num_documents"]
            on_gpu = stats["on_gpu"]
            doc_processor_stats = stats.get("document_processor", {})
        else:
            num_docs = 0
            on_gpu = False
            doc_processor_stats = {}
        
        return {
            "status": "healthy" if RAG_COMPONENTS_AVAILABLE and num_docs > 0 else "degraded",
            "name": self.name,
            "description": self.description,
            "components": {
                "rag_system": "active" if RAG_COMPONENTS_AVAILABLE else "unavailable",
                "vector_store": "loaded" if self.vector_store else "not loaded",
                "document_processor": "loaded" if self.document_processor else "not loaded",
                "faiss_index": f"loaded ({num_docs} docs)" if num_docs > 0 else "empty",
                "gpu_acceleration": "enabled" if on_gpu else "disabled"
            },
            "statistics": {
                "indexed_documents": num_docs,
                "cached_queries": len(self.query_cache),
                "index_dimension": stats.get("index_dimension", 0) if self.vector_store else 0,
                "files_processed": doc_processor_stats.get("files_processed", 0),
                "extraction_errors": doc_processor_stats.get("extraction_errors", 0),
                "total_chunks": doc_processor_stats.get("total_chunks", 0),
                "ocr_success_rate": f"{doc_processor_stats.get('ocr_successes', 0)}/{doc_processor_stats.get('ocr_attempts', 0)}" if doc_processor_stats.get('ocr_attempts', 0) > 0 else "N/A"
            }
        }
    
    def _get_model_variant(self, model_id: str) -> str:
        """Extract variant from model ID"""
        if "fast" in model_id:
            return "fast"
        return "rag"
    
    def _retrieve_relevant_context(
        self, 
        query: str, 
        top_k: Optional[int] = None
    ) -> Tuple[List[str], List[str], List[float]]:
        """
        Retrieve relevant documents using vector store
        """
        if not RAG_COMPONENTS_AVAILABLE or not self.vector_store:
            return [], [], []
        
        top_k = top_k or self.rag_config["top_k"]
        
        try:
            docs, sources, scores = self.vector_store.retrieve_context(query, top_k)
            return docs, sources, scores
        except Exception as e:
            logger.error(f"Error during retrieval: {e}\n{traceback.format_exc()}")
            return [], [], []
    
    def _extract_uploaded_files(self, body: dict) -> List[Dict[str, Any]]:
        """Extract uploaded files from request body"""
        files = []
        
        # Check for files in various possible locations
        for key in ["files", "file", "uploads", "attachments"]:
            if key in body and body[key]:
                file_data = body[key]
                if isinstance(file_data, list):
                    files.extend(file_data)
                else:
                    files.append(file_data)
        
        return files
    
    def _handle_file_uploads(self, files: List[Dict[str, Any]]) -> str:
        """Process uploaded files using document_processor"""
        if not RAG_COMPONENTS_AVAILABLE or not self.document_processor:
            return "File upload processing is not available. RAG components are not installed."
        
        response = "**File Upload Processing**\n\n"
        processed_files = []
        total_chunks_added = 0
        
        for file_info in files:
            try:
                # Save the uploaded file
                file_path = self.document_processor.save_uploaded_file(file_info)
                response += f"✓ Saved: {file_info.get('name', 'Unknown file')}\n"
                
                # Process and add to index immediately
                if self.vector_store:
                    success = self.vector_store.add_file(file_path)
                    if success:
                        processed_files.append(file_info.get('name', 'Unknown'))
                        response += f"  ✓ Indexed successfully\n"
                    else:
                        response += f"  ✗ Failed to index\n"
                else:
                    response += f"  ⚠ No vector store available for indexing\n"
                    
            except Exception as e:
                response += f"✗ Error processing {file_info.get('name', 'Unknown')}: {str(e)}\n"
                logger.error(f"Error processing file: {e}")
        
        # Get updated statistics
        if self.vector_store:
            stats = self.vector_store.get_index_stats()
            doc_stats = stats.get("document_processor", {})
            
            response += f"\n**Processing Summary:**\n"
            response += f"• Files processed in this session: {doc_stats.get('files_processed', 0)}\n"
            response += f"• Total chunks in index: {stats['num_documents']}\n"
            response += f"• Extraction errors: {doc_stats.get('extraction_errors', 0)}\n"
            
            if doc_stats.get('ocr_attempts', 0) > 0:
                response += f"• OCR success rate: {doc_stats.get('ocr_successes', 0)}/{doc_stats.get('ocr_attempts', 0)}\n"
        
        return response
    
    def _handle_fast_mode(self, query: str) -> str:
        """Handle queries in fast mode without RAG"""
        response = "**Fast Mode Response**\n\n"
        response += f"Query: *{query}*\n\n"
        response += "This is a quick response without document search.\n\n"
        response += "For detailed answers with document references, please use the full RAG mode."
        
        return response
    
    def _analyze_query_intent(self, query: str, messages: List[dict]) -> str:
        """Analyze query intent"""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ["find", "search", "look for", "where"]):
            return "search"
        elif any(word in query_lower for word in ["analyze", "examine", "explain", "what is", "how does"]):
            return "analysis"
        elif any(word in query_lower for word in ["cite", "citation", "reference", "bibliography"]):
            return "citation"
        elif any(word in query_lower for word in ["summarize", "summary", "brief", "overview"]):
            return "summary"
        elif any(word in query_lower for word in ["compare", "difference", "versus", "vs"]):
            return "comparison"
        else:
            return "general"
    
    def _generate_response(
        self,
        query: str,
        intent: str,
        docs: List[str],
        sources: List[str],
        scores: List[float],
        is_chart_request: bool
    ) -> str:
        """Generate response based on intent and context"""
        
        if is_chart_request and docs:
            return self._generate_chart_response(query, docs, sources)
        
        intent_handlers = {
            "search": self._generate_search_response,
            "analysis": self._generate_analysis_response,
            "citation": self._generate_citation_response,
            "summary": self._generate_summary_response,
            "comparison": self._generate_comparison_response,
            "general": self._generate_general_response
        }
        
        handler = intent_handlers.get(intent, self._generate_general_response)
        return handler(query, docs, sources, scores)
    
    def _generate_search_response(
        self, 
        query: str, 
        docs: List[str], 
        sources: List[str], 
        scores: List[float]
    ) -> str:
        """Generate search results response"""
        response = f"**FAIR Library Search Results**\n\n"
        response += f"Query: *{query}*\n\n"
        
        if not docs:
            response += "No relevant documents found in the FAIR library.\n"
            response += "Try different keywords or check if the documents are indexed."
            return response
        
        response += f"Found {len(docs)} relevant document sections:\n\n"
        
        # Show top 5 results
        for i, (doc, source, score) in enumerate(zip(docs[:5], sources[:5], scores[:5])):
            response += f"**{i+1}. {source}**\n"
            response += f"   Relevance Score: {score:.3f}\n"
            response += f"   Preview: {doc[:200]}...\n\n"
        
        if len(docs) > 5:
            response += f"*...and {len(docs) - 5} more results*\n\n"
        
        response += "**Next Steps:**\n"
        response += "• Ask me to analyze specific documents\n"
        response += "• Request a summary of the findings\n"
        response += "• Generate citations for these sources"
        
        return response
    
    def _generate_analysis_response(
        self, 
        query: str, 
        docs: List[str], 
        sources: List[str], 
        scores: List[float]
    ) -> str:
        """Generate analytical response"""
        if not docs:
            return "I couldn't find relevant documents for analysis. Please refine your search or ensure documents are properly indexed."
        
        response = "**Document Analysis**\n\n"
        response += f"Analyzing: *{query}*\n\n"
        response += f"Based on {len(docs)} relevant document sections:\n\n"
        
        # Create a synthesis from top documents
        response += "**Key Information:**\n"
        for i, (doc, source) in enumerate(zip(docs[:3], sources[:3])):
            response += f"\n{i+1}. From {source}:\n"
            response += f"   {doc[:300]}...\n"
        
        response += "\n**Sources Consulted:**\n"
        unique_sources = list(dict.fromkeys(sources[:5]))
        for source in unique_sources:
            response += f"• {source}\n"
        
        return response
    
    def _generate_summary_response(
        self, 
        query: str, 
        docs: List[str], 
        sources: List[str], 
        scores: List[float]
    ) -> str:
        """Generate summary response"""
        if not docs:
            return "No documents found to summarize. Please perform a search first."
        
        response = "**Summary**\n\n"
        response += f"Topic: *{query}*\n\n"
        
        # Combine top documents for summary
        combined_text = " ".join(docs[:3])
        
        response += "**Executive Summary:**\n"
        response += f"{combined_text[:500]}...\n\n"
        
        response += "**Key Points:**\n"
        response += "• Main concepts identified across documents\n"
        response += "• Common themes and patterns\n"
        response += "• Important findings and conclusions\n\n"
        
        response += f"*Summary based on {len(docs)} document sections*"
        
        return response
    
    def _generate_comparison_response(
        self, 
        query: str, 
        docs: List[str], 
        sources: List[str], 
        scores: List[float]
    ) -> str:
        """Generate comparison response"""
        response = "**Comparative Analysis**\n\n"
        response += f"Comparison Query: *{query}*\n\n"
        
        if len(docs) < 2:
            response += "Need at least 2 documents for comparison. "
            response += "Please refine your search to include multiple sources."
            return response
        
        response += "**Comparison Table:**\n\n"
        response += "| Aspect | Document 1 | Document 2 |\n"
        response += "|--------|------------|------------|\n"
        response += f"| Source | {sources[0] if sources else 'N/A'} | {sources[1] if len(sources) > 1 else 'N/A'} |\n"
        response += f"| Relevance | {scores[0]:.3f} | {scores[1]:.3f if len(scores) > 1 else 'N/A'} |\n"
        response += "| Content | [Analysis would go here] | [Analysis would go here] |\n"
        
        return response
    
    def _generate_citation_response(
        self, 
        query: str, 
        docs: List[str], 
        sources: List[str], 
        scores: List[float]
    ) -> str:
        """Generate citations"""
        response = "**Citations & References**\n\n"
        
        if not sources:
            response += "No sources to cite. Please perform a search first."
            return response
        
        unique_sources = list(dict.fromkeys(sources[:10]))
        
        response += "**APA Format:**\n"
        for i, source in enumerate(unique_sources):
            response += f"{i+1}. {source}. FAIR Library Database.\n"
        
        response += "\n**Note:** These are simplified citations. "
        response += "For formal academic work, please verify complete bibliographic information."
        
        return response
    
    def _generate_chart_response(
        self, 
        query: str, 
        docs: List[str], 
        sources: List[str]
    ) -> str:
        """Generate response for chart/visualization requests"""
        response = "**Data Visualization Request**\n\n"
        
        if not docs:
            response += "I need data to create a visualization. "
            response += "Please specify what data you'd like to visualize."
            return response
        
        response += "I found relevant data. Here's what I can visualize:\n\n"
        response += "**Data Sources:**\n"
        for source in sources[:3]:
            response += f"• {source}\n"
        
        response += "\n**Suggested Visualizations:**\n"
        response += "• Bar chart for categorical data\n"
        response += "• Line graph for time series\n"
        response += "• Scatter plot for correlations\n\n"
        
        response += "To generate the chart, I would need to extract specific data points. "
        response += "Please specify exactly what you'd like to visualize."
        
        return response
    
    def _generate_general_response(
        self, 
        query: str, 
        docs: List[str], 
        sources: List[str], 
        scores: List[float]
    ) -> str:
        """Generate general response"""
        response = "**FAIR Library Assistant**\n\n"
        
        if docs:
            response += f"I found {len(docs)} relevant documents for your query: *{query}*\n\n"
            
            # Show brief preview
            response += "**Top Result:**\n"
            response += f"Source: {sources[0] if sources else 'Unknown'}\n"
            response += f"Preview: {docs[0][:300]}...\n\n"
            
            response += "**How can I help you further?**\n"
            response += "• Search for specific information\n"
            response += "• Analyze the documents in detail\n"
            response += "• Generate a summary\n"
            response += "• Create citations\n"
        else:
            response += f"I couldn't find specific documents about: *{query}*\n\n"
            response += "**Try:**\n"
            response += "• Using different keywords\n"
            response += "• Checking if documents are properly indexed\n"
            response += "• Uploading relevant documents\n"
        
        return response
    
    def _handle_rebuild_index(self) -> str:
        """Handle index rebuild command"""
        if not self.vector_store:
            return "Vector store not available. Cannot rebuild index."
        
        response = "**Rebuilding FAISS Index**\n\n"
        response += "This may take a few minutes depending on the number of documents...\n\n"
        
        try:
            # Define progress callback
            def progress_cb(progress: float, status: str):
                logger.info(f"Rebuild progress: {progress*100:.1f}% - {status}")
            
            # Rebuild index
            success = self.vector_store.rebuild_index_from_directory(progress_cb)
            
            if success:
                stats = self.vector_store.get_index_stats()
                response += "✓ **Index rebuilt successfully!**\n\n"
                response += f"• Documents indexed: {stats['num_documents']}\n"
                response += f"• Unique sources: {stats['num_sources']}\n"
                response += f"• GPU acceleration: {'Enabled' if stats['on_gpu'] else 'Disabled'}\n"
                
                doc_stats = stats.get('document_processor', {})
                if doc_stats:
                    response += f"\n**Processing Statistics:**\n"
                    response += f"• Files processed: {doc_stats.get('files_processed', 0)}\n"
                    response += f"• Total chunks created: {doc_stats.get('total_chunks', 0)}\n"
                    response += f"• Extraction errors: {doc_stats.get('extraction_errors', 0)}\n"
            else:
                response += "✗ Failed to rebuild index. Check logs for details."
                
        except Exception as e:
            response += f"✗ Error during rebuild: {str(e)}"
            logger.error(f"Index rebuild error: {e}")
        
        return response
    
    def _handle_stats_request(self) -> str:
        """Handle statistics request"""
        response = "**FAIR Library Assistant Statistics**\n\n"
        
        if self.vector_store:
            stats = self.vector_store.get_index_stats()
            
            response += "**Vector Store:**\n"
            response += f"• Documents indexed: {stats['num_documents']}\n"
            response += f"• Unique sources: {stats['num_sources']}\n"
            response += f"• Index dimension: {stats['index_dimension']}\n"
            response += f"• GPU acceleration: {'Enabled' if stats['on_gpu'] else 'Disabled'}\n"
            
            doc_stats = stats.get('document_processor', {})
            if doc_stats:
                response += f"\n**Document Processing:**\n"
                response += f"• Files processed: {doc_stats.get('files_processed', 0)}\n"
                response += f"• Total chunks: {doc_stats.get('total_chunks', 0)}\n"
                response += f"• Extraction errors: {doc_stats.get('extraction_errors', 0)}\n"
                response += f"• OCR attempts: {doc_stats.get('ocr_attempts', 0)}\n"
                response += f"• OCR successes: {doc_stats.get('ocr_successes', 0)}\n"
        else:
            response += "Vector store not initialized.\n"
        
        response += f"\n**Cache:**\n"
        response += f"• Cached queries: {len(self.query_cache)}/{self.max_cache_size}\n"
        
        return response
    
    def _handle_clear_index(self) -> str:
        """Handle clear index command"""
        if not self.vector_store:
            return "Vector store not available."
        
        try:
            self.vector_store.clear_index()
            self.query_cache.clear()
            
            if self.document_processor:
                self.document_processor.reset_stats()
            
            return "✓ **Index cleared successfully!**\n\nAll documents have been removed from the index.\nUpload new files or use `/rebuild` to recreate the index from the files directory."
            
        except Exception as e:
            logger.error(f"Error clearing index: {e}")
            return f"✗ Error clearing index: {str(e)}"
    
    def _handle_debug_request(self) -> str:
        """Handle debug request to check system state"""
        response = "**Debug Information**\n\n"
        
        # Check file system
        response += "**File System:**\n"
        response += f"• FILES_DIRECTORY: {FILES_DIRECTORY}\n"
        response += f"• Directory exists: {os.path.exists(FILES_DIRECTORY)}\n"
        
        if os.path.exists(FILES_DIRECTORY):
            files = os.listdir(FILES_DIRECTORY)
            response += f"• Files found: {len(files)}\n"
            for f in files[:5]:  # Show first 5
                response += f"  - {f}\n"
            if len(files) > 5:
                response += f"  ... and {len(files) - 5} more\n"
        
        response += f"\n**FAISS Store:**\n"
        response += f"• FAISS_STORE_DIR: {FAISS_STORE_DIR}\n"
        response += f"• Index file exists: {os.path.exists(os.path.join(FAISS_STORE_DIR, 'index.faiss'))}\n"
        response += f"• Mapping file exists: {os.path.exists(os.path.join(FAISS_STORE_DIR, 'mapping.pkl'))}\n"
        
        # Check vector store state
        if self.vector_store:
            response += f"\n**Vector Store State:**\n"
            stats = self.vector_store.get_index_stats()
            response += f"• Documents in memory: {stats['num_documents']}\n"
            response += f"• Index loaded: {stats['index_exists']}\n"
            response += f"• Index dimension: {stats['index_dimension']}\n"
            
            # Test retrieval
            response += f"\n**Test Retrieval:**\n"
            test_query = "test"
            try:
                docs, sources, scores = self.vector_store.retrieve_context(test_query, top_k_final=3)
                response += f"• Test query '{test_query}' returned {len(docs)} results\n"
                if docs:
                    response += f"• First result preview: {docs[0][:100]}...\n"
                    response += f"• First source: {sources[0]}\n"
            except Exception as e:
                response += f"• Test retrieval failed: {str(e)}\n"
        
        return response
    
    def _generate_error_response(self, error: Exception) -> str:
        """Generate error response"""
        return (
            "**Error Processing Request**\n\n"
            "I encountered an issue while processing your request.\n"
            "Please try rephrasing your question or contact support.\n\n"
            f"Error type: `{type(error).__name__}`"
        )