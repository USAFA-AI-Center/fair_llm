"""
Library Assistant Pipeline for FAIR_LLM
"""

import logging
import json
import os
import traceback
from typing import Union, Generator, Iterator, List, Dict, Any, Optional, Tuple
from datetime import datetime
import asyncio
from pathlib import Path
import numpy as np
import sys

logger = logging.getLogger(__name__)

from web_ui.core.base_pipeline import BasePipeline
from web_ui.config.pipeline_config import PipelineConfig

# Import the document processing and vector store components
try:
    # Import document processing from utils
    from utils.document_processor import (
        extract_text_with_fallback,
        split_text_semantic,
        ensure_files_directory_exists,
        save_uploaded_file
    )
    # Check if load_documents_from_folder exists
    try:
        from utils.document_processor import load_documents_from_folder
    except ImportError:
        load_documents_from_folder = None
        logger.warning("load_documents_from_folder not available in document_processor")
    
    logger.info("Successfully imported document processor from utils")
    
    # Import embedding models directly
    from sentence_transformers import SentenceTransformer, CrossEncoder
    import faiss
    import numpy as np
    
    # Create model loader functions that accept model names as parameters
    _embedding_model = None
    _cross_encoder = None
    
    def get_embedding_model(model_name: str):
        global _embedding_model
        if _embedding_model is None:
            logger.info(f"Loading embedding model: {model_name}...")
            _embedding_model = SentenceTransformer(model_name)
        return _embedding_model
    
    def get_cross_encoder(model_name: str):
        global _cross_encoder
        if _cross_encoder is None:
            logger.info(f"Loading cross-encoder model: {model_name}...")
            _cross_encoder = CrossEncoder(model_name)
        return _cross_encoder
    
    # Build FAISS index function
    def build_faiss_index(documents: List[str], sources: List[str], embedding_model_name: str) -> Optional[Any]:
        """Build FAISS index without Streamlit dependencies"""
        if not documents:
            logger.warning("Cannot build FAISS index: No documents provided.")
            return None

        logger.info(f"Encoding {len(documents)} document chunks...")
        model = get_embedding_model(embedding_model_name)
        embs = np.array(model.encode(documents, batch_size=32, show_progress_bar=False), dtype="float32")
        faiss.normalize_L2(embs)

        index_dim = embs.shape[1]
        index = faiss.IndexIDMap(faiss.IndexFlatIP(index_dim))
        ids = np.arange(len(documents), dtype="int64")
        index.add_with_ids(embs, ids)
        logger.info(f"FAISS index built with {index.ntotal} entries, dimension {index_dim}.")

        return index
    
    RAG_COMPONENTS_AVAILABLE = True
    
except ImportError as e:
    RAG_COMPONENTS_AVAILABLE = False
    logger.warning(f"RAG components not available: {e}")
    logger.error(f"Import error details: {traceback.format_exc()}")
    
    # Define fallback functions
    def ensure_files_directory_exists():
        os.makedirs("docs/", exist_ok=True)
    
    extract_text_with_fallback = None
    split_text_semantic = None
    load_documents_from_folder = None
    save_uploaded_file = None
    get_embedding_model = None
    get_cross_encoder = None
    build_faiss_index = None


class LibraryAssistantPipeline(BasePipeline):
    """
    FAIR Library Assistant with integrated RAG, file processing, and visualization
    """
    
    def __init__(self, config: PipelineConfig):
        super().__init__(config)
        self.name = "FAIR Library Assistant Pipeline"
        self.description = "AI-powered library assistant for FAIR with document search and analysis"
        
        # Component initialization
        self.embedding_model = None
        self.cross_encoder = None
        self.llm_client = None  # For future LLM integration
        
        # Pipeline state storage (mimics Streamlit session state)
        self.pipeline_state = {
            "index": None,
            "gpu_index": None,
            "faiss_on_gpu": False,
            "documents": [],
            "sources": [],
            "index_dim": None
        }
        
        # Cache for performance
        self.query_cache = {}
        self.max_cache_size = 100
        
        # Configuration - using attributes from Pydantic model
        self.rag_config = {
            "embedding_model": config.embedding_model,
            "cross_encoder_model": config.cross_encoder_model,
            "chunk_size": config.max_semantic_chunk_chars,
            "top_k": config.top_k,
            "files_directory": config.files_directory,
            "faiss_store_dir": config.faiss_store_dir,
            "faiss_index_path": config.faiss_index_path,
            "faiss_mapping_path": config.faiss_mapping_path,
            "supported_extensions": config.supported_extensions,
            "chart_keywords": config.chart_keywords,
            "retrieval_pool_multiplier": config.retrieval_pool_multiplier,
            "max_initial_retrieval_docs": config.max_initial_retrieval_docs
        }
        
        # Store other config values we might need
        self.llm_models = {
            "final_model": config.final_model,
            "error_check_model": config.error_check_model,
            "chart_model": config.deepseek_32b_model,
            "extract_agent": config.extract_agent,
            "json_agent": config.json_agent
        }
        
        # Ensure directories exist
        if RAG_COMPONENTS_AVAILABLE and ensure_files_directory_exists:
            ensure_files_directory_exists()
        os.makedirs(self.rag_config["faiss_store_dir"], exist_ok=True)
    
    async def startup(self):
        """Initialize all pipeline components"""
        logger.info(f"Starting up {self.name}...")
        
        if not RAG_COMPONENTS_AVAILABLE:
            logger.error("RAG components not available. Pipeline will run in limited mode.")
            return
        
        try:
            # Initialize embedding models
            logger.info("Loading embedding models...")
            if get_embedding_model:
                self.embedding_model = get_embedding_model(self.rag_config["embedding_model"])
            if get_cross_encoder:
                self.cross_encoder = get_cross_encoder(self.rag_config["cross_encoder_model"])
            
            # Load existing FAISS index if available
            await self._load_existing_faiss_index()
            
            # Initialize LLM client if needed
            # self.llm_client = await self._initialize_llm_client()
            
            logger.info(f"{self.name} started successfully")
            
        except Exception as e:
            logger.error(f"Error during startup: {e}\n{traceback.format_exc()}")
            raise
    
    async def shutdown(self):
        """Cleanup all pipeline resources"""
        logger.info(f"Shutting down {self.name}...")
        
        # Clear GPU resources if used
        if self.pipeline_state.get("faiss_on_gpu"):
            self.pipeline_state["gpu_index"] = None
            self.pipeline_state["faiss_on_gpu"] = False
        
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
            
            # Check for file uploads first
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
            
            # Retrieve relevant context using RAG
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
        
        # Update RAG configuration - using getattr for Pydantic model
        if hasattr(new_config, "rag_settings"):
            self.rag_config.update(new_config.rag_settings)
        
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
        
        if RAG_COMPONENTS_AVAILABLE:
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
        num_docs = len(self.pipeline_state.get("documents", []))
        
        return {
            "status": "healthy" if RAG_COMPONENTS_AVAILABLE and num_docs > 0 else "degraded",
            "name": self.name,
            "description": self.description,
            "components": {
                "rag_system": "active" if RAG_COMPONENTS_AVAILABLE else "unavailable",
                "embedding_model": "loaded" if self.embedding_model else "not loaded",
                "cross_encoder": "loaded" if self.cross_encoder else "not loaded",
                "faiss_index": f"loaded ({num_docs} docs)" if num_docs > 0 else "empty",
                "gpu_acceleration": "enabled" if self.pipeline_state.get("faiss_on_gpu") else "disabled"
            },
            "statistics": {
                "indexed_documents": num_docs,
                "cached_queries": len(self.query_cache),
                "index_dimension": self.pipeline_state.get("index_dim", 0)
            }
        }
    
    def _get_model_variant(self, model_id: str) -> str:
        """Extract variant from model ID"""
        if "fast" in model_id:
            return "fast"
        return "rag"
    
    async def _load_existing_faiss_index(self):
        """Load existing FAISS index if available"""
        if not RAG_COMPONENTS_AVAILABLE:
            return
        
        faiss_index_path = self.rag_config["faiss_index_path"]
        faiss_mapping_path = self.rag_config["faiss_mapping_path"]
        
        if os.path.exists(faiss_index_path) and os.path.exists(faiss_mapping_path):
            try:
                import faiss
                import pickle
                
                # Load index
                self.pipeline_state["index"] = faiss.read_index(faiss_index_path)
                self.pipeline_state["index_dim"] = self.pipeline_state["index"].d
                
                # Load document mappings
                with open(faiss_mapping_path, "rb") as f:
                    mapping = pickle.load(f)
                self.pipeline_state["documents"] = mapping["documents"]
                self.pipeline_state["sources"] = mapping["sources"]
                
                # Try GPU if available
                import torch
                if torch.cuda.is_available():
                    try:
                        res = faiss.StandardGpuResources()
                        self.pipeline_state["gpu_index"] = faiss.index_cpu_to_gpu(
                            res, 0, self.pipeline_state["index"]
                        )
                        self.pipeline_state["faiss_on_gpu"] = True
                        logger.info("FAISS index loaded and moved to GPU")
                    except Exception as e:
                        logger.warning(f"Could not move FAISS to GPU: {e}")
                
                logger.info(f"Loaded existing FAISS index with {len(self.pipeline_state['documents'])} documents")
                
            except Exception as e:
                logger.error(f"Failed to load existing index: {e}")
    
    def _retrieve_relevant_context(
        self, 
        query: str, 
        top_k: Optional[int] = None
    ) -> Tuple[List[str], List[str], List[float]]:
        """Retrieve relevant documents using the RAG system"""
        if not RAG_COMPONENTS_AVAILABLE:
            return [], [], []
        
        if not self.pipeline_state.get("index") or not self.pipeline_state.get("documents"):
            logger.warning("No index or documents available for retrieval")
            return [], [], []
        
        top_k = top_k or self.rag_config["top_k"]
        
        try:
            # Fallback: direct implementation
            logger.info("Using direct retrieval implementation")
            
            # Get embeddings
            q_emb = np.array(self.embedding_model.encode([query]), dtype="float32")
            import faiss
            faiss.normalize_L2(q_emb)
            
            # Search index
            search_index = self.pipeline_state.get("gpu_index") or self.pipeline_state.get("index")
            num_candidates = min(
                top_k * self.rag_config["retrieval_pool_multiplier"], 
                self.rag_config["max_initial_retrieval_docs"], 
                len(self.pipeline_state["documents"])
            )
            
            D, I = search_index.search(q_emb, num_candidates)
            
            # Get candidates
            valid_indices = [idx for idx in I[0] if 0 <= idx < len(self.pipeline_state["documents"])]
            candidate_docs = [self.pipeline_state["documents"][i] for i in valid_indices]
            candidate_srcs = [self.pipeline_state["sources"][i] for i in valid_indices]
            
            # Re-rank with cross-encoder
            if self.cross_encoder and candidate_docs:
                pairs = [(query, doc) for doc in candidate_docs]
                cross_scores = self.cross_encoder.predict(pairs, show_progress_bar=False).tolist()
                
                # Sort by cross-encoder scores
                results = list(zip(candidate_docs, candidate_srcs, cross_scores))
                results.sort(key=lambda x: x[2], reverse=True)
                
                # Get top K
                final_docs = [r[0] for r in results[:top_k]]
                final_srcs = [r[1] for r in results[:top_k]]
                final_scores = [r[2] for r in results[:top_k]]
            else:
                # Fallback to FAISS scores
                final_docs = candidate_docs[:top_k]
                final_srcs = candidate_srcs[:top_k]
                final_scores = D[0][:top_k].tolist()
            
            return final_docs, final_srcs, final_scores
            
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
        """Process uploaded files"""
        if not RAG_COMPONENTS_AVAILABLE:
            return "File upload processing is not available. RAG components are not installed."
        
        response = "**File Upload Processing**\n\n"
        
        for file_info in files:
            try:
                # TODO:: test ensure file structure from OpenWebUI can be handled
                response += f"Processing: {file_info.get('name', 'Unknown file')}\n"
                
            except Exception as e:
                response += f"Error processing file: {str(e)}\n"
                logger.error(f"Error processing file: {e}")
        
        response += "\nNote: File processing through the pipeline requires additional setup."
        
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
        response += " Ask me to analyze specific documents\n"
        response += " Request a summary of the findings\n"
        response += " Generate citations for these sources"
        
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
        response += " Main concepts identified across documents\n"
        response += " Common themes and patterns\n"
        response += " Important findings and conclusions\n\n"
        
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
            response += f" {source}\n"
        
        response += "\n**Suggested Visualizations:**\n"
        response += " Bar chart for categorical data\n"
        response += " Line graph for time series\n"
        response += " Scatter plot for correlations\n\n"
        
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
            response += "Search for specific information\n"
            response += "Analyze the documents in detail\n"
            response += "Generate a summary\n"
            response += "Create citations\n"
        else:
            response += f"I couldn't find specific documents about: *{query}*\n\n"
            response += "**Try:**\n"
            response += " Using different keywords\n"
            response += " Checking if documents are properly indexed\n"
            response += " Uploading relevant documents\n"
        
        return response
    
    def _generate_error_response(self, error: Exception) -> str:
        """Generate error response"""
        return (
            "**Error Processing Request**\n\n"
            "I encountered an issue while processing your request.\n"
            "Please try rephrasing your question or contact support.\n\n"
            f"Error type: `{type(error).__name__}`"
        )