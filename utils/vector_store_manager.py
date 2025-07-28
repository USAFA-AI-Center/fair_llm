"""
Vector Store Manager - Refactored without Streamlit dependencies
"""

import os
import pickle
import numpy as np
import faiss
import torch
from typing import List, Tuple, Optional, Dict, Any, Callable
import traceback
import logging

from sentence_transformers import SentenceTransformer, CrossEncoder

from utils.document_processor import DocumentProcessor

# Set up logging
logger = logging.getLogger(__name__)

# Import from llm_config
try:
    from core.llm_config import (
        EMBEDDING_MODEL_NAME, 
        CROSS_ENCODER_MODEL_NAME,
        FAISS_STORE_DIR, 
        FILES_DIRECTORY,
        RETRIEVAL_POOL_MULTIPLIER, 
        MAX_INITIAL_RETRIEVAL_DOCS,
        MAX_SEMANTIC_CHUNK_CHARS,
        SUPPORTED_EXTENSIONS
    )
    # Compute derived paths
    FAISS_INDEX_PATH = os.path.join(FAISS_STORE_DIR, "index.faiss")
    FAISS_MAPPING_PATH = os.path.join(FAISS_STORE_DIR, "mapping.pkl")
except ImportError:
    # Fallback defaults if import fails
    logger.warning("Could not import from core.llm_config, using defaults")
    EMBEDDING_MODEL_NAME = "sentence-transformers/multi-qa-mpnet-base-dot-v1"
    CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    FAISS_STORE_DIR = "/app/faiss_store"
    FAISS_INDEX_PATH = os.path.join(FAISS_STORE_DIR, "index.faiss")
    FAISS_MAPPING_PATH = os.path.join(FAISS_STORE_DIR, "mapping.pkl")
    FILES_DIRECTORY = "/app/docs"
    RETRIEVAL_POOL_MULTIPLIER = 3
    MAX_INITIAL_RETRIEVAL_DOCS = 75
    MAX_SEMANTIC_CHUNK_CHARS = 1500
    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv", ".xlsx", ".sql", ".pptx"}

# Set FAISS OpenMP threads
faiss.omp_set_num_threads(os.cpu_count() or 1)


class VectorStoreManager:
    """
    Manages FAISS vector store and document retrieval without Streamlit dependencies
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the vector store manager
        
        Args:
            config: Optional configuration dictionary to override defaults
        """
        self.config = config or {}
        
        # Model configurations
        self.embedding_model_name = self.config.get("embedding_model_name", EMBEDDING_MODEL_NAME)
        self.cross_encoder_model_name = self.config.get("cross_encoder_model_name", CROSS_ENCODER_MODEL_NAME)
        
        # Path configurations
        self.faiss_store_dir = self.config.get("faiss_store_dir", FAISS_STORE_DIR)
        self.faiss_index_path = os.path.join(self.faiss_store_dir, "index.faiss")
        self.faiss_mapping_path = os.path.join(self.faiss_store_dir, "mapping.pkl")
        self.files_directory = self.config.get("files_directory", FILES_DIRECTORY)
        
        # Retrieval configurations
        self.retrieval_pool_multiplier = self.config.get("retrieval_pool_multiplier", RETRIEVAL_POOL_MULTIPLIER)
        self.max_initial_retrieval_docs = self.config.get("max_initial_retrieval_docs", MAX_INITIAL_RETRIEVAL_DOCS)
        
        # Initialize models (lazy loading)
        self._embedding_model = None
        self._cross_encoder = None
        
        # Initialize document processor with same config
        self.document_processor = DocumentProcessor({
            "files_directory": self.files_directory,
            "max_chunk_chars": self.config.get("max_chunk_chars", MAX_SEMANTIC_CHUNK_CHARS),
            "supported_extensions": self.config.get("supported_extensions", SUPPORTED_EXTENSIONS),
            "enable_ocr": self.config.get("enable_ocr", True),
            "ocr_dpi": self.config.get("ocr_dpi", 200)
        })
        
        # Initialize index state
        self.index = None
        self.gpu_index = None
        self.documents = []
        self.sources = []
        self.index_dim = None
        self.faiss_on_gpu = False
        
        logger.info(f"VectorStoreManager initialized with embedding model: {self.embedding_model_name}")
    
    @property
    def embedding_model(self):
        """Lazy loading of embedding model"""
        if self._embedding_model is None:
            logger.info(f"Loading embedding model: {self.embedding_model_name}...")
            self._embedding_model = SentenceTransformer(self.embedding_model_name)
        return self._embedding_model
    
    @property
    def cross_encoder(self):
        """Lazy loading of cross encoder"""
        if self._cross_encoder is None:
            logger.info(f"Loading cross-encoder model: {self.cross_encoder_model_name}...")
            self._cross_encoder = CrossEncoder(self.cross_encoder_model_name)
        return self._cross_encoder
    
    def build_faiss_index(self, documents: List[str], sources: List[str]) -> Optional[faiss.IndexIDMap]:
        """
        Build FAISS index from documents
        
        Args:
            documents: List of document chunks
            sources: List of source identifiers
            
        Returns:
            FAISS index or None if failed
        """
        if not documents:
            logger.warning("Cannot build FAISS index: No documents provided.")
            return None

        logger.info(f"Starting to encode {len(documents)} document chunks for FAISS index...")
        
        # Encode documents
        embs = np.array(
            self.embedding_model.encode(documents, batch_size=64, show_progress_bar=False), 
            dtype="float32"
        )
        logger.info("Document encoding complete.")
        faiss.normalize_L2(embs)

        # Build index
        self.index_dim = embs.shape[1]
        index = faiss.IndexIDMap(faiss.IndexFlatIP(self.index_dim))
        ids = np.arange(len(documents), dtype="int64")
        index.add_with_ids(embs, ids)
        
        logger.info(f"FAISS index built on CPU with {index.ntotal} entries, dimension {self.index_dim}.")

        # Save index and mappings
        try:
            os.makedirs(self.faiss_store_dir, exist_ok=True)
            faiss.write_index(index, self.faiss_index_path)
            
            with open(self.faiss_mapping_path, "wb") as f:
                pickle.dump({"documents": documents, "sources": sources}, f)
                
            logger.info(f"FAISS index and mappings saved to {self.faiss_store_dir}.")
        except Exception as e:
            logger.error(f"Error saving FAISS index/mapping: {e}\n{traceback.format_exc()}")
            raise
        
        return index
    
    def load_existing_index(self) -> bool:
        """
        Load existing FAISS index from disk
        
        Returns:
            True if successfully loaded, False otherwise
        """
        if not os.path.exists(self.faiss_index_path) or not os.path.exists(self.faiss_mapping_path):
            return False
        
        try:
            logger.info(f"Loading existing FAISS index from {self.faiss_index_path}...")
            
            # Load index
            cpu_index = faiss.read_index(self.faiss_index_path)
            self.index = cpu_index
            self.index_dim = cpu_index.d
            
            # Try to move to GPU if available
            if torch.cuda.is_available():
                try:
                    res = faiss.StandardGpuResources()
                    self.gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                    self.faiss_on_gpu = True
                    logger.info("Loaded FAISS index and successfully moved to GPU.")
                except Exception as e_gpu:
                    logger.warning(f"Loaded FAISS index from disk, but failed to move to GPU: {e_gpu}. Using CPU.")
                    self.faiss_on_gpu = False
            else:
                logger.info("Loaded FAISS index from disk (CPU only).")
            
            # Load mappings
            with open(self.faiss_mapping_path, "rb") as f_map:
                mapping = pickle.load(f_map)
            self.documents = mapping["documents"]
            self.sources = mapping["sources"]
            
            logger.info(f"Successfully loaded {len(self.documents)} documents and {len(self.sources)} sources from mapping.")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load existing index: {e}\n{traceback.format_exc()}")
            return False
    
    def load_or_build_index(self, progress_callback: Optional[Callable[[float, str], None]] = None) -> bool:
        """
        Load existing index or build a new one
        
        Args:
            progress_callback: Optional callback function(progress: float, status: str)
            
        Returns:
            True if index is ready, False otherwise
        """
        # Try loading existing index first
        if self.load_existing_index():
            logger.info(f"Using existing FAISS index with {len(self.documents)} chunks.")
            if progress_callback:
                progress_callback(1.0, f"Loaded existing index with {len(self.documents)} documents")
            return True
        
        # Build new index
        logger.info("Building new FAISS index...")
        if progress_callback:
            progress_callback(0.0, "Starting to build new index...")
        
        # Define a progress wrapper for document loading
        def doc_progress_wrapper(progress: float, status: str):
            if progress_callback:
                # Scale document loading progress to 0-0.8 of total progress
                progress_callback(progress * 0.8, status)
        
        # Load documents
        docs, srcs = self.document_processor.load_documents_from_folder(self.files_directory, doc_progress_wrapper)
        
        if not docs:
            logger.warning("No documents found to build an index. Please add documents to the directory.")
            if progress_callback:
                progress_callback(1.0, "No documents found")
            return False
        
        if progress_callback:
            progress_callback(0.8, "Building FAISS index...")
        
        try:
            # Build index
            cpu_index = self.build_faiss_index(docs, srcs)
            if cpu_index is not None:
                self.index = cpu_index
                self.documents = docs
                self.sources = srcs
                
                # Try GPU acceleration
                if torch.cuda.is_available():
                    try:
                        logger.info("CUDA available, attempting to move FAISS index to GPU...")
                        res = faiss.StandardGpuResources()
                        self.gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                        self.faiss_on_gpu = True
                        logger.info("FAISS index successfully built and moved to GPU.")
                    except Exception as e:
                        logger.warning(f"Could not move FAISS index to GPU: {e}. Using CPU index.")
                        self.faiss_on_gpu = False
                else:
                    self.faiss_on_gpu = False
                    logger.info("CUDA not available, FAISS index will remain on CPU.")
                
                if progress_callback:
                    progress_callback(1.0, f"Successfully indexed {len(docs)} documents")
                
                logger.info(f"Successfully indexed {len(docs)} document chunks from {len(set(srcs))} effective source parts.")
                return True
            else:
                logger.error("Index building returned None.")
                if progress_callback:
                    progress_callback(1.0, "Index building failed")
                return False
                
        except Exception as ex:
            logger.error(f"Unexpected error during index building: {ex}\n{traceback.format_exc()}")
            if progress_callback:
                progress_callback(1.0, f"Error: {str(ex)}")
            return False
    
    def retrieve_context(self, query: str, top_k_final: int = 15) -> Tuple[List[str], List[str], List[float]]:
        """
        Retrieve relevant context for a query
        
        Args:
            query: Search query
            top_k_final: Number of final results to return
            
        Returns:
            Tuple of (documents, sources, scores)
        """
        logger.info(f"Retrieving context for query (top {top_k_final} final): '{query[:70]}...'")
        
        if self.index is None:
            logger.warning("FAISS Index not available for retrieval.")
            return [], [], []
        
        if not self.documents:
            logger.info("No documents in the index to search.")
            return [], [], []
        
        logger.info(f"Index contains {len(self.documents)} documents")
        
        # Encode query
        try:
            q_emb = np.array(self.embedding_model.encode([query]), dtype="float32")
            faiss.normalize_L2(q_emb)
            logger.info(f"Query embedding shape: {q_emb.shape}")
        except Exception as e:
            logger.error(f"Failed to encode query: {e}")
            return [], [], []
        
        # Select search index (GPU or CPU)
        search_index = self.gpu_index if self.faiss_on_gpu else self.index
        if search_index is None:
            logger.error("Search index (CPU or GPU) is None before search.")
            return [], [], []
        
        # Calculate number of candidates
        num_docs_in_index = len(self.documents)
        num_candidates = min(
            top_k_final * self.retrieval_pool_multiplier, 
            self.max_initial_retrieval_docs, 
            num_docs_in_index
        )
        
        logger.info(f"Searching for {num_candidates} candidates from {num_docs_in_index} documents")
        
        if num_candidates == 0:
            logger.info("Number of candidates for FAISS search is 0.")
            return [], [], []
        
        # FAISS search
        logger.info(f"Retrieving top {num_candidates} candidates from FAISS...")
        try:
            D, I = search_index.search(q_emb, num_candidates)
            logger.info(f"FAISS search returned D shape: {D.shape}, I shape: {I.shape}")
            logger.info(f"First 10 indices: {I[0][:10].tolist()}")
            logger.info(f"First 10 distances: {D[0][:10].tolist()}")
        except Exception as faiss_e:
            logger.error(f"FAISS search failed: {faiss_e}\n{traceback.format_exc()}")
            return [], [], []
        
        # Filter valid indices
        valid_indices = [idx for idx in I[0] if 0 <= idx < num_docs_in_index]
        logger.info(f"Valid indices after filtering: {len(valid_indices)} out of {len(I[0])}")
        
        if not valid_indices:
            logger.warning("No valid indices after filtering!")
            logger.info(f"Raw indices from FAISS: {I[0].tolist()}")
            return [], [], []
        
        candidate_docs = [self.documents[i] for i in valid_indices]
        candidate_srcs = [self.sources[i] for i in valid_indices]
        candidate_faiss_scores = [D[0][i] for i, original_idx in enumerate(I[0]) if original_idx in valid_indices]
        
        logger.info(f"Retrieved {len(candidate_docs)} candidates for reranking")
        
        if not candidate_docs:
            logger.info("No valid candidates retrieved from FAISS after filtering indices.")
            return [], [], []
        
        # Re-rank with cross-encoder
        logger.info(f"Re-ranking {len(candidate_docs)} candidates with CrossEncoder...")
        cross_input_pairs = [(query, doc) for doc in candidate_docs]
        
        try:
            cross_scores = self.cross_encoder.predict(cross_input_pairs, show_progress_bar=False).tolist()
            logger.info(f"Cross-encoder scores range: {min(cross_scores):.3f} to {max(cross_scores):.3f}")
        except Exception as cross_e:
            logger.error(f"CrossEncoder prediction failed: {cross_e}\n{traceback.format_exc()}")
            logger.warning("Falling back to FAISS scores.")
            
            # Fallback to FAISS scores
            sorted_by_faiss = sorted(zip(candidate_faiss_scores, candidate_docs, candidate_srcs), reverse=True)
            final_docs = [doc for _, doc, _ in sorted_by_faiss[:top_k_final]]
            final_srcs = [src for _, _, src in sorted_by_faiss[:top_k_final]]
            final_scores = [score for score, _, _ in sorted_by_faiss[:top_k_final]]
            return final_docs, final_srcs, final_scores
        
        # Combine and sort results
        combined_results = []
        for i in range(len(candidate_docs)):
            combined_results.append({
                "doc": candidate_docs[i],
                "src": candidate_srcs[i],
                "faiss_score": candidate_faiss_scores[i],
                "cross_score": cross_scores[i]
            })
        
        combined_results.sort(key=lambda x: x["cross_score"], reverse=True)
        
        # Get top K results
        final_docs = [res["doc"] for res in combined_results[:top_k_final]]
        final_srcs = [res["src"] for res in combined_results[:top_k_final]]
        final_cross_scores = [res["cross_score"] for res in combined_results[:top_k_final]]
        
        logger.info(f"Retrieved and re-ranked {len(final_docs)} documents for the query.")
        if final_docs:
            logger.info(f"Top result preview: {final_docs[0][:100]}...")
        
        return final_docs, final_srcs, final_cross_scores
    
    def add_documents(self, new_documents: List[str], new_sources: List[str]) -> bool:
        """
        Add new documents to the existing index
        
        Args:
            new_documents: List of new document chunks
            new_sources: List of new source identifiers
            
        Returns:
            True if successful, False otherwise
        """
        if not new_documents:
            logger.warning("No new documents to add.")
            return False
        
        try:
            # Combine with existing documents
            all_documents = self.documents + new_documents
            all_sources = self.sources + new_sources
            
            # Rebuild the entire index
            logger.info(f"Rebuilding index with {len(new_documents)} new documents...")
            new_index = self.build_faiss_index(all_documents, all_sources)
            
            if new_index is not None:
                self.index = new_index
                self.documents = all_documents
                self.sources = all_sources
                
                # Update GPU index if using GPU
                if self.faiss_on_gpu and torch.cuda.is_available():
                    try:
                        res = faiss.StandardGpuResources()
                        self.gpu_index = faiss.index_cpu_to_gpu(res, 0, new_index)
                    except Exception as e:
                        logger.warning(f"Could not update GPU index: {e}")
                        self.faiss_on_gpu = False
                
                logger.info(f"Successfully added {len(new_documents)} documents to index.")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error adding documents: {e}\n{traceback.format_exc()}")
            return False
    
    def add_file(self, file_path: str) -> bool:
        """
        Add a single file to the existing index
        
        Args:
            file_path: Path to the file to add
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Process the file
            new_chunks, new_sources = self.document_processor.process_file(file_path)
            
            if not new_chunks:
                logger.warning(f"No content extracted from {file_path}")
                return False
            
            # Add to index
            return self.add_documents(new_chunks, new_sources)
            
        except Exception as e:
            logger.error(f"Error adding file {file_path}: {e}\n{traceback.format_exc()}")
            return False
    
    def clear_index(self):
        """Clear the current index and all documents"""
        self.index = None
        self.gpu_index = None
        self.documents = []
        self.sources = []
        self.index_dim = None
        self.faiss_on_gpu = False
        logger.info("Index and documents cleared.")
    
    def rebuild_index_from_directory(self, progress_callback: Optional[Callable[[float, str], None]] = None) -> bool:
        """
        Rebuild the entire index from the configured directory
        
        Args:
            progress_callback: Optional progress callback
            
        Returns:
            True if successful, False otherwise
        """
        # Clear existing index
        self.clear_index()
        
        # Reset document processor stats
        self.document_processor.reset_stats()
        
        # Load and build new index
        return self.load_or_build_index(progress_callback)
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the current index"""
        doc_processor_stats = self.document_processor.get_stats()
        
        return {
            "num_documents": len(self.documents),
            "num_sources": len(set(self.sources)) if self.sources else 0,
            "index_dimension": self.index_dim,
            "on_gpu": self.faiss_on_gpu,
            "index_exists": self.index is not None,
            "document_processor": doc_processor_stats
        }