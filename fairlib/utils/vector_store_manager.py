# fairlib.utils/vector_store_manager.py

import streamlit as st
import os
import pickle
import numpy as np
import faiss
import torch
from typing import List, Tuple, Optional
import traceback

from sentence_transformers import SentenceTransformer, CrossEncoder

from llm_utils import log_message, logger
from llm_config import (
    EMBEDDING_MODEL_NAME, CROSS_ENCODER_MODEL_NAME,
    FAISS_STORE_DIR, FAISS_INDEX_PATH, FAISS_MAPPING_PATH, FILES_DIRECTORY,
    RETRIEVAL_POOL_MULTIPLIER, MAX_INITIAL_RETRIEVAL_DOCS
)
from document_processor import load_documents_from_folder # Corrected import

# Set FAISS OpenMP threads
faiss.omp_set_num_threads(os.cpu_count() or 1)

@st.cache_resource
def get_embedding_model():
    log_message(f"Loading embedding model: {EMBEDDING_MODEL_NAME}...")
    return SentenceTransformer(EMBEDDING_MODEL_NAME)

@st.cache_resource
def get_cross_encoder():
    log_message(f"Loading cross-encoder model: {CROSS_ENCODER_MODEL_NAME}...")
    return CrossEncoder(CROSS_ENCODER_MODEL_NAME)


def build_faiss_index(documents: List[str], sources: List[str]) -> Optional[faiss.IndexIDMap]:
    if not documents:
        log_message("Cannot build FAISS index: No documents provided.", "warning")
        return None

    log_message(f"Starting to encode {len(documents)} document chunks for FAISS index...")
    # Make sure get_embedding_model is available
    model = get_embedding_model()
    embs = np.array(model.encode(documents, batch_size=64, show_progress_bar=True), dtype="float32")
    log_message("Document encoding complete.")
    faiss.normalize_L2(embs)

    st.session_state.index_dim = embs.shape[1]
    index = faiss.IndexIDMap(faiss.IndexFlatIP(st.session_state.index_dim))
    ids = np.arange(len(documents), dtype="int64")
    index.add_with_ids(embs, ids)
    log_message(f"FAISS index built on CPU with {index.ntotal} entries, dimension {st.session_state.index_dim}.")

    # GPU handling will be done in load_or_build_index when assigning to session_state
    
    try:
        os.makedirs(FAISS_STORE_DIR, exist_ok=True)
        faiss.write_index(index, FAISS_INDEX_PATH)
        with open(FAISS_MAPPING_PATH, "wb") as f:
            pickle.dump({"documents": documents, "sources": sources}, f)
        log_message(f"FAISS index and mappings saved to {FAISS_STORE_DIR}.")
    except Exception as e:
        logger.error(f"Error saving FAISS index/mapping: {e}\n{traceback.format_exc()}")
        st.error(f"Could not save FAISS index: {e}")
    
    return index


def load_or_build_index():
    st.session_state.faiss_on_gpu = False

    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_MAPPING_PATH):
        try:
            log_message(f"Loading existing FAISS index from {FAISS_INDEX_PATH}...")
            cpu_index = faiss.read_index(FAISS_INDEX_PATH)
            st.session_state.index = cpu_index # Store CPU index first
            st.session_state.index_dim = cpu_index.d

            if torch.cuda.is_available():
                try:
                    res = faiss.StandardGpuResources()
                    st.session_state.gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                    st.session_state.faiss_on_gpu = True
                    log_message("Loaded FAISS index and successfully moved to GPU.")
                except Exception as e_gpu:
                    st.warning(f"Loaded FAISS index from disk, but failed to move to GPU: {e_gpu}. Using CPU.")
                    logger.error(f"FAISS to GPU error on load: {traceback.format_exc()}")
            else:
                 log_message("Loaded FAISS index from disk (CPU only).")

            with open(FAISS_MAPPING_PATH, "rb") as f_map:
                mapping = pickle.load(f_map)
            st.session_state.documents = mapping["documents"]
            st.session_state.sources   = mapping["sources"]
            st.info(f"Loaded existing FAISS index with {len(st.session_state.documents)} chunks.")
            log_message(f"Successfully loaded {len(st.session_state.documents)} documents and {len(st.session_state.sources)} sources from mapping.")
            return
        except Exception as e:
            st.error(f"Failed to load existing index: {e}. Rebuilding index.")
            logger.error(f"Failed to load index: {traceback.format_exc()}")

    log_message("Building new FAISS index...", "info")
    st.info("Building new FAISS index...")
    
    # Need to pass Streamlit UI elements for progress display
    if "progress_bar" not in st.session_state or st.session_state.progress_bar is None:
        st.session_state.progress_bar = st.progress(0)
    if "status_text" not in st.session_state or st.session_state.status_text is None:
        st.session_state.status_text = st.empty()
        
    docs, srcs = load_documents_from_folder(
        FILES_DIRECTORY, 
        st.session_state.progress_bar, 
        st.session_state.status_text
    )

    if not docs:
        st.warning("No documents found to build an index. Please upload supported files.")
        log_message("No documents found to build an index.", "warning")
        st.session_state.index = None
        st.session_state.documents = []
        st.session_state.sources = []
        return

    try:
        cpu_index = build_faiss_index(docs, srcs)
        if cpu_index is not None:
            st.session_state.index = cpu_index
            st.session_state.documents = docs
            st.session_state.sources = srcs
            
            if torch.cuda.is_available():
                try:
                    log_message("CUDA available, attempting to move NEW FAISS index to GPU...")
                    res = faiss.StandardGpuResources()
                    st.session_state.gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
                    st.session_state.faiss_on_gpu = True
                    log_message("New FAISS index successfully built and moved to GPU.")
                except Exception as e:
                    st.warning(f"Could not move newly built FAISS index to GPU: {e}. Using CPU index.")
                    logger.error(f"FAISS to GPU error (new index): {traceback.format_exc()}")
                    st.session_state.faiss_on_gpu = False # Ensure it's false
            else:
                st.session_state.faiss_on_gpu = False
                log_message("CUDA not available, new FAISS index will remain on CPU.")

            st.success(f"Successfully indexed {len(docs)} document chunks from {len(set(srcs))} effective source parts.")
            log_message("New FAISS index built and loaded into session state.")
        else:
            st.error("Index building returned None. Check logs.")
            log_message("Index building returned None.", "error")

    except ValueError as ve:
        st.error(f"Failed to build index due to ValueError: {ve}")
        logger.error(f"Index build ValueError: {ve}\n{traceback.format_exc()}")
        st.session_state.index = None
    except Exception as ex:
        st.error(f"An unexpected error occurred during index building: {ex}")
        logger.error(f"Unexpected index build error: {ex}\n{traceback.format_exc()}")
        st.session_state.index = None


def retrieve_context(query: str, top_k_final: int) -> Tuple[List[str], List[str], List[float]]:
    log_message(f"Retrieving context for query (top {top_k_final} final): '{query[:70]}...'")
    if "index" not in st.session_state or st.session_state.index is None:
        logger.warning("FAISS Index not available in session state for retrieval.")
        return [], [], []
    if not st.session_state.get("documents"):
        logger.info("No documents in the index to search.")
        return [], [], []

    emb_model = get_embedding_model()
    cross_model = get_cross_encoder()

    q_emb = np.array(emb_model.encode([query]), dtype="float32")
    faiss.normalize_L2(q_emb)

    search_index = st.session_state.gpu_index if st.session_state.get('faiss_on_gpu', False) else st.session_state.index
    if search_index is None:
        logger.error("Search index (CPU or GPU) is None before search.")
        return [], [], []

    num_docs_in_index = len(st.session_state.documents)
    num_candidates = min(top_k_final * RETRIEVAL_POOL_MULTIPLIER, MAX_INITIAL_RETRIEVAL_DOCS, num_docs_in_index)

    if num_candidates == 0:
        logger.info("Number of candidates for FAISS search is 0.")
        return [], [], []

    log_message(f"Retrieving top {num_candidates} candidates from FAISS...")
    try:
        D, I = search_index.search(q_emb, num_candidates)
    except Exception as faiss_e:
        logger.error(f"FAISS search failed: {faiss_e}\n{traceback.format_exc()}")
        st.error(f"Error during document retrieval: {faiss_e}")
        return [], [], []

    valid_indices = [idx for idx in I[0] if 0 <= idx < num_docs_in_index]

    candidate_docs = [st.session_state.documents[i] for i in valid_indices]
    candidate_srcs = [st.session_state.sources[i] for i in valid_indices]
    candidate_faiss_scores = [D[0][i] for i, original_idx in enumerate(I[0]) if original_idx in valid_indices]

    if not candidate_docs:
        logger.info("No valid candidates retrieved from FAISS after filtering indices.")
        return [], [], []

    log_message(f"Re-ranking {len(candidate_docs)} candidates with CrossEncoder...")
    cross_input_pairs = [(query, doc) for doc in candidate_docs]
    try:
        cross_scores = cross_model.predict(cross_input_pairs, show_progress_bar=False).tolist()
    except Exception as cross_e:
        logger.error(f"CrossEncoder prediction failed: {cross_e}\n{traceback.format_exc()}")
        st.warning("Cross-encoder re-ranking failed. Falling back to FAISS scores.")
        sorted_by_faiss = sorted(zip(candidate_faiss_scores, candidate_docs, candidate_srcs), reverse=True)
        final_docs = [doc for _, doc, _ in sorted_by_faiss[:top_k_final]]
        final_srcs = [src for _, _, src in sorted_by_faiss[:top_k_final]]
        final_scores = [score for score, _, _ in sorted_by_faiss[:top_k_final]]
        return final_docs, final_srcs, final_scores

    combined_results = []
    for i in range(len(candidate_docs)):
        combined_results.append({
            "doc": candidate_docs[i],
            "src": candidate_srcs[i],
            "faiss_score": candidate_faiss_scores[i],
            "cross_score": cross_scores[i]
        })

    combined_results.sort(key=lambda x: x["cross_score"], reverse=True)

    final_docs = [res["doc"] for res in combined_results[:top_k_final]]
    final_srcs = [res["src"] for res in combined_results[:top_k_final]]
    final_cross_scores = [res["cross_score"] for res in combined_results[:top_k_final]]

    log_message(f"Retrieved and re-ranked {len(final_docs)} documents for the query.")
    return final_docs, final_srcs, final_cross_scores