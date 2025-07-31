"""
Library Assistant Pipeline for FAIR_LLM
"""
# TODO:: Change the doc loader, and vector store manager to tools

import os
import sys

# Enable debugging
DEBUG_MODE = os.environ.get('ENABLE_PIPELINE_DEBUG', 'false').lower() == 'true'
if DEBUG_MODE:
    try:
        import debugpy
        if not debugpy.is_client_connected():
            debugpy.listen(("0.0.0.0", 5678))
            print("Debugger listening on port 5678", flush=True)
            print("⏸Waiting for debugger to attach...", flush=True)
            debugpy.wait_for_client()
            print("Debugger attached!", flush=True)
    except Exception as e:
        print(f"Failed to setup debugger: {e}", flush=True)

import logging
import os
import traceback
from typing import Union, Generator, Iterator, List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

from web_ui.core.base_pipeline import BasePipeline
from web_ui.config.pipeline_config import PipelineConfig
from web_ui.config.library_assistant_config import LibraryAssistantPipelineConfig

try:
    from utils.document_processor import DocumentProcessor
    from utils.vector_store_manager import VectorStoreManager
    from utils.rag_prompts import RAGPromptBuilder

    from fairlib import (
        settings,
        Message,
        OpenAIAdapter,
        OllamaAdapter,
    )
    
    logger.info("Successfully imported all components including LLM support")
    RAG_COMPONENTS_AVAILABLE = True
    LLM_COMPONENTS_AVAILABLE = True
    
except ImportError as e:
    RAG_COMPONENTS_AVAILABLE = False
    LLM_COMPONENTS_AVAILABLE = False
    logger.warning(f"Some components not available: {e}")
    logger.error(f"Import error details: {traceback.format_exc()}")


class LibraryAssistantPipeline(BasePipeline):
    """
    FAIR Library Assistant Pipeline
    Uses generic RAG system with library-specific features
    """
    
    def __init__(self, config: PipelineConfig):
        super().__init__(config)
        
        self.pipeline_config = LibraryAssistantPipelineConfig.get_default_config()
        
        self.name = "FAIR Library Assistant Pipeline"
        self.description = "AI-powered library assistant for FAIR with document search and analysis"
        
        self.vector_store = None
        self.document_processor = None
        self.llm = None
        
        # Initialize RAG components using generic RAG configuration
        if RAG_COMPONENTS_AVAILABLE and hasattr(settings, 'rag_system'):
            rag_config = settings.rag_system
            
            # Create configuration for RAG components
            rag_component_config = {
                "files_directory": rag_config.paths.files_directory,
                "vector_store_dir": rag_config.paths.vector_store_dir,
                "max_chunk_chars": rag_config.document_processing.max_chunk_chars,
                "supported_extensions": set(rag_config.document_processing.supported_extensions),
                "enable_ocr": rag_config.document_processing.enable_ocr,
                "ocr_dpi": rag_config.document_processing.ocr_dpi,
                "embedding_model_name": rag_config.embeddings.embedding_model,
                "cross_encoder_model_name": rag_config.embeddings.cross_encoder_model,
                "retrieval_pool_multiplier": rag_config.retrieval.pool_multiplier,
                "max_initial_retrieval_docs": rag_config.retrieval.max_initial_retrieval_docs,
                "use_gpu": rag_config.vector_store.use_gpu,
            }
            
            self.document_processor = DocumentProcessor(rag_component_config)
            self.vector_store = VectorStoreManager(rag_component_config)
            
            # Store RAG configuration for later use
            self.rag_config = {
                "default_top_k": rag_config.retrieval.default_top_k,
                "rerank_enabled": rag_config.retrieval.rerank_enabled,
            }
        else:
            logger.warning("RAG system configuration not found in settings")
            self.rag_config = {
                "default_top_k": 15,
                "rerank_enabled": True,
            }
        
        if hasattr(settings, 'cache'):
            self.cache_enabled = settings.cache.query_cache_enabled
            self.max_cache_size = min(
                settings.cache.max_cache_size,
                self.pipeline_config.max_query_cache_size
            )
        else:
            self.cache_enabled = True
            self.max_cache_size = self.pipeline_config.max_query_cache_size
        
        if LLM_COMPONENTS_AVAILABLE:
            self._initialize_llm()
        
        # Cache for responses
        self.query_cache = {} if self.cache_enabled else None
        
        self.conversation_history = []
        self.max_history_length = self.pipeline_config.max_conversation_history

        # Ensure directories exist
        if RAG_COMPONENTS_AVAILABLE and self.document_processor:
            self.document_processor.ensure_files_directory()
            if hasattr(settings, 'rag_system'):
                os.makedirs(settings.rag_system.paths.vector_store_dir, exist_ok=True)
    
    def _initialize_llm(self):
        """Initialize the LLM adapter"""
        try:
            final_model_key = self.pipeline_config.models.final_model
            
            if final_model_key not in settings.models:
                raise ValueError(f"Model '{final_model_key}' not found in settings.models")
            
            model_config = settings.models[final_model_key]
            
            # Determine which LLM adapter to use based on provider
            if model_config.provider == "openai":
                api_key = settings.api_keys.openai_api_key
                if not api_key:
                    raise ValueError("OpenAI API key not configured in settings.yml")
                
                self.llm = OpenAIAdapter(
                    api_key=api_key,
                    model_name=model_config.model_name
                )
                logger.info(f"Initialized OpenAI adapter with model: {model_config.model_name}")
                
            elif model_config.provider == "ollama":
                # Use Ollama for local models
                self.llm = OllamaAdapter(
                    model_name=model_config.model_name,
                    temperature=model_config.temperature,
                    max_tokens=model_config.max_tokens
                )
                logger.info(f"Initialized Ollama adapter with model: {model_config.model_name}")
                
            elif model_config.provider == "anthropic":
                # TODO:: initialize Anthropic adapter here
                raise NotImplementedError("Anthropic adapter not yet implemented in pipeline")
            else:
                raise ValueError(f"Unknown provider: {model_config.provider}")
            
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}\n{traceback.format_exc()}")
            self.llm = None
    
    def inlet(self, body: dict, user: dict = None) -> dict:
        """
        Pre-process requests for the library assistant
        """
        # Use parent inlet for file handling
        body = super().inlet(body)
        return body

    async def startup(self):
        """Initialize all pipeline components"""
        logger.info(f"Starting up {self.name}...")
        
        if not RAG_COMPONENTS_AVAILABLE:
            logger.error("RAG components not available. Pipeline will run in limited mode.")
            return
        
        try:
            logger.info("Loading or building vector store index...")
            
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
        
        self.conversation_history.clear()

        if self.query_cache is not None:
            self.query_cache.clear()
        
        logger.info(f"{self.name} shutdown complete")
    
    def process_request(self, user_message: str, model_id: str, messages: List[dict], body: dict) -> Union[str, Generator, Iterator]:
        """Process library-related requests using RAG prompt builders"""
        file_response = ""
        
        # Check if this was a file-only upload marked by inlet
        is_file_only_upload = body.get("__file_only_upload__", False)
        
        # Check for pre-processed file response from file_input_handler
        file_upload_response = body.get("file_upload_response", "")
        if file_upload_response:
            return file_upload_response
        
        uploaded_files = self._extract_uploaded_files(body)
        has_files = bool(uploaded_files)
        
        # Process files if present
        if has_files:
            logger.info(f"Processing {len(uploaded_files)} uploaded file(s)")
            file_response = self._handle_file_uploads(uploaded_files)
    
        if is_file_only_upload and has_files:
            logger.info("File-only upload detected, returning file response")
            return file_response
        
        if user_message in ["[File Upload - Processing]", "[File Upload - See results above]", "[File Upload]"]:
            if has_files:
                return file_response
            else:
                return "No files found to process."
        
        # Skip other system/automated messages
        if self._should_skip_message(user_message, body, messages):
            return ""
        
        try:
            # Detect intent for the text query
            intent = self._detect_intent(user_message, body)
            logger.info(f"Detected intent: {intent} for query: {user_message[:50]}...")
            
            if intent == "admin":
                admin_response = self._handle_direct_command(user_message)
                if file_response:
                    return f"{file_response}\n\n---\n\n**Admin Command Response:**\n\n{admin_response}"
                return admin_response
            
            # Check cache
            if self.cache_enabled and self.query_cache is not None:
                cache_key = f"{user_message}:{model_id}:{intent}:{has_files}"
                if cache_key in self.query_cache:
                    logger.info(f"Returning cached response for: {user_message[:50]}...")
                    cached = self.query_cache[cache_key]
                    # If we processed new files, prepend file response
                    if file_response:
                        return f"{file_response}\n\n---\n\n**Query Response:**\n\n{cached}"
                    return cached
            
            # Process with RAG + LLM using appropriate prompt builder
            if self.llm and self.vector_store:
                prompt_builder = RAGPromptBuilder.create_prompt_builder_for_intent(intent)
                docs, sources, scores = self._retrieve_relevant_context(user_message)
                context = self._format_retrieved_context(docs, sources, scores)
                
                # Get additional context
                additional_context = self._get_additional_context(intent, docs, sources)
                
                # If files were uploaded, add that to context
                if has_files:
                    file_names = [f.get('name', 'Unknown') for f in uploaded_files]
                    additional_context["uploaded_files"] = f"User uploaded {len(uploaded_files)} file(s): {', '.join(file_names)}"
                
                # Build prompt with context
                prompt_messages = RAGPromptBuilder.build_prompt_with_context(
                    prompt_builder=prompt_builder,
                    query=user_message,
                    context=context,
                    additional_context=additional_context,
                    messages=self._convert_messages_for_builder(messages)
                )
                
                # Generate response from LLM
                response = self._generate_llm_response(prompt_messages)
                
                self._update_conversation_history(user_message, response)
                if self.cache_enabled and self.query_cache is not None:
                    self.query_cache[cache_key] = response
                    self._manage_cache_size()
                
                # Combine file and query responses if needed
                if file_response:
                    return f"{file_response}\n\n---\n\n**Response to your query:**\n\n{response}"
                
                return response
            else:
                fallback = self._generate_fallback_response(user_message)
                if file_response:
                    return f"{file_response}\n\n---\n\n{fallback}"
                return fallback
                
        except Exception as e:
            logger.error(f"Error processing request: {e}\n{traceback.format_exc()}")
            
            # Try to use error prompt builder
            try:
                error_builder = RAGPromptBuilder.create_error_response_prompt_builder()
                error_messages = error_builder.build_message_list(
                    history=[],
                    user_input=f"Error occurred while processing your request: {str(e)}"
                )
                if self.llm:
                    error_response = self._generate_llm_response(error_messages)
                    if file_response:
                        return f"{file_response}\n\n---\n\n**Error:**\n\n{error_response}"
                    return error_response
            except Exception as e2:
                logger.error(f"Error in error handling: {e2}")
            
            # Final fallback
            basic_error = self._generate_error_response(e)
            if file_response:
                return f"{file_response}\n\n---\n\n{basic_error}"
            return basic_error
    
    def _retrieve_relevant_context(
        self, 
        query: str, 
        top_k: Optional[int] = None
    ) -> Tuple[List[str], List[str], List[float]]:
        """Retrieve relevant documents using vector store"""
        if not self.vector_store:
            return [], [], []
        
        top_k = top_k or self.rag_config["default_top_k"]
        
        try:
            docs, sources, scores = self.vector_store.retrieve_context(query, top_k)
            logger.info(f"Retrieved {len(docs)} documents for query: {query[:50]}...")
            return docs, sources, scores
        except Exception as e:
            logger.error(f"Error during retrieval: {e}")
            return [], [], []
    
    def _build_messages_with_context(
        self,
        query: str,
        docs: List[str],
        sources: List[str],
        scores: List[float],
        messages: List[dict]
    ) -> List[Message]:
        """Build message list for LLM with RAG context"""
        # Start with system message
        system_message = Message(
            role="system",
            content=(
                "You are the FAIR Library Assistant, an expert in document retrieval and analysis. "
                "You have access to a comprehensive document library. "
                "When answering questions, use the provided context from retrieved documents. "
                "Always cite your sources when making claims based on the documents. "
                "If the documents don't contain relevant information, acknowledge this clearly."
            )
        )
        
        message_list = [system_message]
        
        # Add conversation history (last few messages for context)
        if messages and len(messages) > 1:
            for msg in messages[-4:-1]:  # Last 4 messages, excluding current
                if isinstance(msg, dict) and 'role' in msg and 'content' in msg:
                    message_list.append(Message(role=msg['role'], content=msg['content']))
        
        user_content = f"Query: {query}\n\n"
        
        if docs:
            user_content += "Retrieved Documents:\n"
            user_content += "=" * 50 + "\n"
            
            max_context_chars = self.pipeline_config.max_context_chars
            current_chars = 0
            
            for i, (doc, source, score) in enumerate(zip(docs, sources, scores)):
                doc_preview = doc[:500]  # Limit each doc preview
                doc_content = f"\n[Document {i+1}]\n"
                doc_content += f"Source: {source}\n"
                doc_content += f"Relevance Score: {score:.3f}\n"
                doc_content += f"Content:\n{doc_preview}...\n"
                doc_content += "-" * 30 + "\n"
                
                if current_chars + len(doc_content) > max_context_chars:
                    break
                
                user_content += doc_content
                current_chars += len(doc_content)
            
            user_content += "\nPlease answer the query based on the retrieved documents above."
        else:
            user_content += "\nNo relevant documents were found in the library. Please answer based on your general knowledge."
        
        message_list.append(Message(role="user", content=user_content))
        
        return message_list
    
    def _update_conversation_history(self, user_message: str, assistant_response: str):
        """Update conversation history"""
        self.conversation_history.append({
            "user": user_message,
            "assistant": assistant_response
        })
        
        # Keep only recent history
        if len(self.conversation_history) > self.max_history_length:
            self.conversation_history = self.conversation_history[-self.max_history_length:]
    
    def _handle_direct_command(self, command: str) -> str:
        """Handle direct admin commands"""
        command = command.lower().strip()
        
        # Check if command is in allowed list
        command_base = command.split()[0]
        if command_base not in self.pipeline_config.admin_commands:
            return f"Unknown command: {command_base}. Available commands: {', '.join(self.pipeline_config.admin_commands)}"
        
        if command.startswith("/rebuild"):
            return self._handle_rebuild_index()
        elif command.startswith("/stats"):
            return self._handle_stats_request()
        elif command.startswith("/clear"):
            return self._handle_clear_index()
        elif command.startswith("/debug"):
            return self._handle_debug_request()
        elif command.startswith("/search"):
            query = command.replace("/search", "").strip()
            if query:
                return self._handle_direct_search(query)
            else:
                return "Please provide a search query. Usage: /search <your query>"
        else:
            return f"Command not implemented: {command}"
    
    def _handle_direct_search(self, query: str) -> str:
        """Handle direct search command"""
        if not self.vector_store:
            return "Vector store not available for search."
        
        docs, sources, scores = self._retrieve_relevant_context(query)
        
        if not docs:
            return f"No documents found for query: '{query}'"
        
        response = f"**Search Results for:** {query}\n\n"
        response += f"Found {len(docs)} relevant documents:\n\n"
        
        for i, (doc, source, score) in enumerate(zip(docs[:5], sources[:5], scores[:5])):
            response += f"**{i+1}. {source}**\n"
            response += f"   Relevance Score: {score:.3f}\n"
            response += f"   Preview: {doc[:200]}...\n\n"
        
        if len(docs) > 5:
            response += f"*...and {len(docs) - 5} more results*"
        
        return response
    
    def file_input_handler(self, files: List[Dict[str, Any]], body: dict, user: dict = None) -> dict:
        """
        This method is called specifically for file uploads in some OpenWebUI versions
        """
        logger.info(f"file_input_handler called with {len(files)} files")
        
        # Process files immediately
        file_response = self._handle_file_uploads(files)
        
        # Inject the response into the body
        body["file_upload_response"] = file_response
        
        # Ensure a message exists to trigger process_request
        if "messages" not in body or not body["messages"]:
            body["messages"] = [{
                "role": "user",
                "content": "[File Upload - See results above]"
            }]
        
        return body
    
    def _handle_file_uploads(self, files: List[Dict[str, Any]]) -> str:
        """Process uploaded files"""
        if not RAG_COMPONENTS_AVAILABLE or not self.document_processor:
            return "File upload processing is not available. RAG components are not installed."
        
        response = "**File Upload Processing**\n\n"
        processed_count = 0
        
        for file_info in files:
            try:
                file_path = self.document_processor.save_uploaded_file(file_info)
                file_name = file_info.get('name', 'Unknown file')
                
                if self.vector_store:
                    success = self.vector_store.add_file(file_path)
                    if success:
                        response += f"✓ {file_name} - Successfully indexed\n"
                        processed_count += 1
                    else:
                        response += f"✗ {file_name} - Failed to index\n"
                else:
                    response += f"✗ {file_name} - No vector store available\n"
                    
            except Exception as e:
                response += f"✗ {file_info.get('name', 'Unknown')} - Error: {str(e)}\n"
                logger.error(f"Error processing file: {e}")
        
        if self.vector_store:
            stats = self.vector_store.get_index_stats()
            response += f"\n**Summary:**\n"
            response += f"• Files processed: {processed_count}\n"
            response += f"• Total documents in index: {stats['num_documents']}\n"
        
        return response
    
    def _handle_rebuild_index(self) -> str:
        """Handle index rebuild command"""
        if not self.vector_store:
            return "Vector store not available. Cannot rebuild index."
        
        response = "**Rebuilding Vector Store Index**\n\n"
        response += "This may take a few minutes depending on the number of documents...\n\n"
        
        try:
            def progress_cb(progress: float, status: str):
                logger.info(f"Rebuild progress: {progress*100:.1f}% - {status}")
            
            success = self.vector_store.rebuild_index_from_directory(progress_cb)
            
            if success:
                stats = self.vector_store.get_index_stats()
                response += "✓ **Index rebuilt successfully!**\n\n"
                response += f"• Documents indexed: {stats['num_documents']}\n"
                response += f"• Unique sources: {stats['num_sources']}\n"
                response += f"• GPU acceleration: {'Enabled' if stats['on_gpu'] else 'Disabled'}\n"
            else:
                response += "✗ Failed to rebuild index. Check logs for details."
                
        except Exception as e:
            response += f"✗ Error during rebuild: {str(e)}"
            logger.error(f"Index rebuild error: {e}")
        
        return response
    
    def _handle_stats_request(self) -> str:
        """Handle statistics request"""
        response = "**FAIR Library Assistant Statistics**\n\n"
        
        # Vector Store Stats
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
        else:
            response += "Vector store not initialized.\n"
        
        # LLM Status
        response += f"\n**LLM Status:**\n"
        response += f"• LLM Available: {'Yes' if self.llm else 'No'}\n"
        if self.llm:
            model_key = self.pipeline_config.models.final_model
            model_config = settings.models[model_key]
            response += f"• Model: {model_config.model_name} (via {model_config.provider})\n"
        
        # Cache Stats
        response += f"\n**Cache:**\n"
        response += f"• Cache Enabled: {'Yes' if self.cache_enabled else 'No'}\n"
        if self.cache_enabled and self.query_cache is not None:
            response += f"• Cached queries: {len(self.query_cache)}/{self.max_cache_size}\n"
        
        # Conversation History
        response += f"\n**Conversation History:**\n"
        response += f"• Messages stored: {len(self.conversation_history)}/{self.max_history_length}\n"
        
        # Pipeline Configuration
        response += f"\n**Pipeline Configuration:**\n"
        response += f"• Pipeline Version: {self.pipeline_config.pipeline_version}\n"
        response += f"• Charting Enabled: {'Yes' if self.pipeline_config.enable_charting else 'No'}\n"
        response += f"• Bibliography Enabled: {'Yes' if self.pipeline_config.enable_bibliography else 'No'}\n"
        
        return response
    
    def _handle_clear_index(self) -> str:
        """Handle clear index command"""
        if not self.vector_store:
            return "Vector store not available."
        
        try:
            self.vector_store.clear_index()
            if self.query_cache is not None:
                self.query_cache.clear()
            self.conversation_history.clear()
            
            if self.document_processor:
                self.document_processor.reset_stats()
            
            return "✓ **Index cleared successfully!**\n\nAll documents have been removed from the index.\nCache and conversation history also cleared."
            
        except Exception as e:
            logger.error(f"Error clearing index: {e}")
            return f"✗ Error clearing index: {str(e)}"
    
    def _handle_debug_request(self) -> str:
        """Handle debug request"""
        response = "**Debug Information**\n\n"
        
        response += "**System Configuration:**\n"
        if hasattr(settings, 'rag_system'):
            rag_config = settings.rag_system
            response += f"• Files Directory: {rag_config.paths.files_directory}\n"
            response += f"• Vector Store Dir: {rag_config.paths.vector_store_dir}\n"
            response += f"• Embedding Model: {rag_config.embeddings.embedding_model}\n"
            response += f"• Vector Store Backend: {rag_config.vector_store.backend}\n"
        
        response += f"\n**Pipeline Configuration:**\n"
        response += f"• Pipeline Name: {self.pipeline_config.pipeline_name}\n"
        response += f"• Final Model: {self.pipeline_config.models.final_model}\n"
        response += f"• Max Context Chars: {self.pipeline_config.max_context_chars}\n"
        
        response += f"\n**Component Status:**\n"
        response += f"• RAG Components: {'Available' if RAG_COMPONENTS_AVAILABLE else 'Not Available'}\n"
        response += f"• LLM Components: {'Available' if LLM_COMPONENTS_AVAILABLE else 'Not Available'}\n"
        response += f"• LLM: {'Initialized' if self.llm else 'Not Initialized'}\n"
        response += f"• Vector Store: {'Initialized' if self.vector_store else 'Not Initialized'}\n"
        response += f"• Document Processor: {'Initialized' if self.document_processor else 'Not Initialized'}\n"
        
        if self.vector_store:
            response += f"\n**Vector Store Test:**\n"
            test_query = "test"
            try:
                docs, sources, scores = self.vector_store.retrieve_context(test_query, top_k_final=3)
                response += f"• Test query '{test_query}' returned {len(docs)} results\n"
                if docs:
                    response += f"• First result preview: {docs[0][:100]}...\n"
            except Exception as e:
                response += f"• Test retrieval failed: {str(e)}\n"
        
        return response
    
    def _generate_fallback_response(self, query: str) -> str:
        """Generate a fallback response when LLM is not available"""
        return (
            "**Library Assistant (Limited Mode)**\n\n"
            "The AI model is not available, but you can still use these commands:\n"
            f"{chr(10).join('• ' + cmd + ' - ' + self._get_command_description(cmd) for cmd in self.pipeline_config.admin_commands)}\n\n"
            f"Your query: *{query}*"
        )
    
    def _get_command_description(self, command: str) -> str:
        """Get description for a command"""
        descriptions = {
            "/search": "Search documents",
            "/rebuild": "Rebuild the index",
            "/stats": "View statistics",
            "/clear": "Clear the index",
            "/debug": "View debug information"
        }
        return descriptions.get(command, "No description available")
    
    def _generate_error_response(self, error: Exception) -> str:
        """Generate error response"""
        return (
            "**Error Processing Request**\n\n"
            "I encountered an issue while processing your request.\n"
            "Please try rephrasing your question or contact support.\n\n"
            f"Error type: `{type(error).__name__}`\n"
            f"Error message: `{str(error)}`"
        )
    
    def _extract_uploaded_files(self, body: dict) -> List[Dict[str, Any]]:
        """Extract uploaded files from request body"""
        files = []
        
        for key in ["files", "file", "uploads", "attachments"]:
            if key in body and body[key]:
                file_data = body[key]
                if isinstance(file_data, list):
                    files.extend(file_data)
                else:
                    files.append(file_data)
        
        return files
    
    def _format_retrieved_context(self, docs: List[str], sources: List[str], scores: List[float]) -> str:
        """Format retrieved documents into a structured context string"""
        if not docs:
            return ""
        
        context_parts = []
        for i, (doc, source, score) in enumerate(zip(docs, sources, scores)):
            context_part = f"[Source: {source}] (Score: {score:.3f})\n{doc}\n"
            context_parts.append(context_part)
        
        return "\n".join(context_parts)

    def _get_additional_context(self, intent: str, docs: List[str], sources: List[str]) -> Dict[str, Any]:
        """Get additional context based on intent"""
        additional_context = {}
        
        if intent == "analysis" and docs:
            # Add metadata about document distribution
            unique_sources = set(sources)
            additional_context["document_overview"] = f"Found {len(docs)} relevant sections from {len(unique_sources)} unique documents"
        
        elif intent == "comparison" and len(set(sources)) > 1:
            # Group documents by source for comparison
            source_groups = {}
            for doc, source in zip(docs, sources):
                if source not in source_groups:
                    source_groups[source] = []
                source_groups[source].append(doc)
            additional_context["source_distribution"] = f"Documents from: {', '.join(source_groups.keys())}"
        
        elif intent == "chart":
            # Extract any numerical data from documents
            # TODO:: ADD ACTUAL DATA EXTRACTION, LEVERAGE TOOLS FROM WEB_SEARCH_PLOT DEMO
            additional_context["data_availability"] = "Numerical data extraction available if documents contain tables or statistics"
        
        return additional_context

    def _convert_messages_for_builder(self, messages: List[dict]) -> List[Message]:
        """Convert OpenWebUI message format to builder Message format"""
        converted = []
        for msg in messages[-5:]:  # Last 5 messages for context
            if isinstance(msg, dict) and 'role' in msg and 'content' in msg:
                converted.append(Message(role=msg['role'], content=msg['content']))
        return converted

    def _generate_llm_response(self, prompt_messages: List[Message]) -> str:
        """Generate response from LLM with proper async handling"""
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            response_message = loop.run_until_complete(self.llm.ainvoke(prompt_messages))
            return response_message.content
        finally:
            loop.close()

    def _manage_cache_size(self):
        """Manage cache size with LRU eviction"""
        if len(self.query_cache) > self.max_cache_size:
            oldest_key = next(iter(self.query_cache))
            del self.query_cache[oldest_key]
    
    # TODO:: UPDATE TO LLM INTENT DETECTION 
    def _detect_intent(self, user_message: str, body: dict = None) -> str:
        """Detect the intent of the user's query to route to appropriate prompt builder"""
        message_lower = user_message.lower()
        
        # Admin commands
        if message_lower.startswith("/"):
            return "admin"
        
        # File uploads
        if self._extract_uploaded_files(body):
            return "upload"
        
        # Analysis keywords
        analysis_keywords = ["analyze", "analysis", "examine", "investigate", "deep dive", "explore"]
        if any(keyword in message_lower for keyword in analysis_keywords):
            return "analysis"
        
        # Summary keywords
        summary_keywords = ["summarize", "summary", "brief", "overview", "tldr", "key points"]
        if any(keyword in message_lower for keyword in summary_keywords):
            return "summary"
        
        # Comparison keywords
        comparison_keywords = ["compare", "versus", "vs", "difference", "better", "pros and cons"]
        if any(keyword in message_lower for keyword in comparison_keywords):
            return "comparison"
        
        # Search/retrieval keywords
        search_keywords = ["search", "find", "look for", "locate", "where is"]
        if any(keyword in message_lower for keyword in search_keywords):
            return "search"
        
        # Citation keywords
        citation_keywords = ["cite", "citation", "reference", "bibliography", "sources"]
        if any(keyword in message_lower for keyword in citation_keywords):
            return "citation"
        
        # Chart/visualization keywords
        chart_keywords = ["chart", "graph", "plot", "visualize", "diagram", "show data"]
        if any(keyword in message_lower for keyword in chart_keywords):
            return "chart"
        
        # Default to general Q&A
        return "general"
    
    async def update_configuration(self, new_config: PipelineConfig):
        """Update pipeline configuration dynamically"""
        self.config = new_config
        logger.info(f"{self.name} configuration updated")

    def _should_skip_message(self, user_message: str, body: dict, messages: List[dict]) -> bool:
        """Filter out non-user messages"""
        # Skip empty messages
        if not user_message or not user_message.strip():
            logger.debug("Skipping empty message")
            return True
        
        # Skip typing indicators or status messages
        skip_patterns = [
            "typing",
            "status",
            "ping",
            "...",
            "__",
        ]
        
        message_lower = user_message.lower().strip()
        for pattern in skip_patterns:
            if pattern in message_lower:
                logger.debug(f"Skipping message with pattern '{pattern}': {user_message[:50]}")
                return True
        
        # Check if this is a real user message by looking at the body
        if "stream" in body and body.get("stream") == True:
            # Check if this is the first message in a stream
            if messages and len(messages) > 0:
                last_message = messages[-1]
                if last_message.get("role") == "user" and last_message.get("content") == user_message:
                    # This is likely the actual user message
                    logger.info(f"Processing user message: {user_message[:50]}...")
                    return False
        
        # Check if this message is identical to a recent assistant message
        if messages and len(messages) > 1:
            for msg in messages[-3:]:  # Check last 3 messages
                if msg.get("role") == "assistant" and msg.get("content") == user_message:
                    logger.debug("Skipping echoed assistant message")
                    return True
        
        # Additional check: look for specific indicators in body
        if body.get("__internal__") or body.get("system_message"):
            logger.debug("Skipping internal/system message")
            return True
        
        # By default, process the message
        return False
    
    def get_capabilities(self) -> List[str]:
        """Return comprehensive list of pipeline capabilities"""
        base_capabilities = [
            "document_search",
            "semantic_search",
            "question_answering",
            "contextual_responses"
        ]
        
        if RAG_COMPONENTS_AVAILABLE and self.vector_store:
            base_capabilities.extend([
                "file_upload_processing",
                "pdf_analysis",
                "ocr_extraction",
                "excel_processing",
                "powerpoint_analysis"
            ])
        
        if LLM_COMPONENTS_AVAILABLE and self.llm:
            base_capabilities.extend([
                "intelligent_responses",
                "multi_document_synthesis",
                "conversation_context"
            ])
        
        # Add pipeline-specific capabilities
        if self.pipeline_config.enable_charting:
            base_capabilities.append("chart_generation")
        
        if self.pipeline_config.enable_bibliography:
            base_capabilities.append("bibliography_generation")
        
        if self.pipeline_config.enable_math_helper:
            base_capabilities.append("mathematical_computation")
        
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
            "status": "healthy" if RAG_COMPONENTS_AVAILABLE and self.llm and num_docs > 0 else "degraded",
            "name": self.name,
            "description": self.description,
            "pipeline_version": self.pipeline_config.pipeline_version,
            "components": {
                "rag_system": "active" if RAG_COMPONENTS_AVAILABLE else "unavailable",
                "llm_system": "active" if LLM_COMPONENTS_AVAILABLE and self.llm else "unavailable",
                "vector_store": "loaded" if self.vector_store else "not loaded",
                "document_processor": "loaded" if self.document_processor else "not loaded",
                "vector_index": f"loaded ({num_docs} docs)" if num_docs > 0 else "empty",
                "gpu_acceleration": "enabled" if on_gpu else "disabled",
                "cache_system": "enabled" if self.cache_enabled else "disabled"
            },
            "statistics": {
                "indexed_documents": num_docs,
                "cached_queries": len(self.query_cache) if self.query_cache else 0,
                "conversation_history": len(self.conversation_history),
                "index_dimension": stats.get("index_dimension", 0) if self.vector_store else 0,
                "files_processed": doc_processor_stats.get("files_processed", 0),
                "extraction_errors": doc_processor_stats.get("extraction_errors", 0),
                "total_chunks": doc_processor_stats.get("total_chunks", 0),
                "ocr_success_rate": f"{doc_processor_stats.get('ocr_successes', 0)}/{doc_processor_stats.get('ocr_attempts', 0)}" if doc_processor_stats.get('ocr_attempts', 0) > 0 else "N/A"
            },
            "configuration": {
                "max_context_chars": self.pipeline_config.max_context_chars,
                "max_conversation_history": self.pipeline_config.max_conversation_history,
                "charting_enabled": self.pipeline_config.enable_charting,
                "bibliography_enabled": self.pipeline_config.enable_bibliography,
                "admin_commands": self.pipeline_config.admin_commands
            }
        }