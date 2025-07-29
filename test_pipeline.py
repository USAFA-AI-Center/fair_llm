#!/usr/bin/env python3
"""
Debug script for testing pipeline components directly
"""
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent))

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

async def test_imports():
    """Test all imports work correctly"""
    print("\n=== Testing Imports ===")
    
    try:
        from fairlib import settings
        print("✓ Settings imported successfully")
        print(f"  - RAG system configured: {hasattr(settings, 'rag_system')}")
    except Exception as e:
        print(f"✗ Failed to import settings: {e}")
        
    try:
        from fairlib import Message
        print("✓ Message imported successfully")
    except Exception as e:
        print(f"✗ Failed to import Message: {e}")
        print("  Checking alternative imports...")
    
    try:
        from utils.document_processor import DocumentProcessor
        print("✓ DocumentProcessor imported successfully")
    except Exception as e:
        print(f"✗ Failed to import DocumentProcessor: {e}")
        
    try:
        from utils.vector_store_manager import VectorStoreManager
        print("✓ VectorStoreManager imported successfully")
    except Exception as e:
        print(f"✗ Failed to import VectorStoreManager: {e}")

async def test_configuration():
    """Test configuration loading"""
    print("\n=== Testing Configuration ===")
    
    try:
        from fairlib import settings
        
        # Test RAG configuration
        if hasattr(settings, 'rag_system'):
            rag = settings.rag_system
            print("✓ RAG System Configuration:")
            print(f"  - Files directory: {rag.paths.files_directory}")
            print(f"  - Vector store dir: {rag.paths.vector_store_dir}")
            print(f"  - Embedding model: {rag.embeddings.embedding_model}")
            print(f"  - Chunk size: {rag.document_processing.max_chunk_chars}")
        else:
            print("✗ No rag_system in settings")
            
        # Test models
        if hasattr(settings, 'models'):
            print(f"✓ Models configured: {len(settings.models)}")
            for name, model in settings.models.items():
                print(f"  - {name}: {model.model_name} ({model.provider})")
        
    except Exception as e:
        print(f"✗ Configuration error: {e}")
        import traceback
        traceback.print_exc()

async def test_pipeline_creation():
    """Test pipeline creation directly"""
    print("\n=== Testing Pipeline Creation ===")
    
    try:
        from web_ui.config.pipeline_config import PipelineConfig
        from web_ui.config.library_assistant_config import LibraryAssistantPipelineConfig
        
        # Create config
        config = PipelineConfig()
        print("✓ PipelineConfig created")
        
        # Test library assistant config
        lib_config = LibraryAssistantPipelineConfig.get_default_config()
        print("✓ LibraryAssistantPipelineConfig created")
        print(f"  - Pipeline name: {lib_config.pipeline_name}")
        print(f"  - Final model: {lib_config.models.final_model}")
        
    except Exception as e:
        print(f"✗ Config creation error: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        from web_ui.core.library_assistant_pipeline import LibraryAssistantPipeline
        
        # Create pipeline
        pipeline = LibraryAssistantPipeline(config)
        print("✓ LibraryAssistantPipeline created")
        
        # Test initialization
        print(f"  - Name: {pipeline.name}")
        print(f"  - LLM available: {pipeline.llm is not None}")
        print(f"  - Vector store available: {pipeline.vector_store is not None}")
        
        # Test startup
        await pipeline.startup()
        print("✓ Pipeline startup successful")
        
        # Test basic functionality
        capabilities = pipeline.get_capabilities()
        print(f"✓ Capabilities: {len(capabilities)} features")
        
        # Test health status
        health = pipeline.get_health_status()
        print(f"✓ Health status: {health['status']}")
        
    except Exception as e:
        print(f"✗ Pipeline creation error: {e}")
        import traceback
        traceback.print_exc()

async def test_rag_components():
    """Test RAG components directly"""
    print("\n=== Testing RAG Components ===")
    
    try:
        from utils.document_processor import DocumentProcessor
        from utils.vector_store_manager import VectorStoreManager
        
        # Test document processor
        doc_processor = DocumentProcessor()
        print("✓ DocumentProcessor created")
        print(f"  - Files directory: {doc_processor.files_directory}")
        print(f"  - OCR enabled: {doc_processor.enable_ocr}")
        
        # Test vector store
        vector_store = VectorStoreManager()
        print("✓ VectorStoreManager created")
        print(f"  - Embedding model: {vector_store.embedding_model_name}")
        print(f"  - GPU requested: {vector_store.use_gpu}")
        
        # Test retrieval
        stats = vector_store.get_index_stats()
        print(f"✓ Index stats: {stats['num_documents']} documents")
        
    except Exception as e:
        print(f"✗ RAG component error: {e}")
        import traceback
        traceback.print_exc()

async def test_message_handling():
    """Test message handling without full pipeline"""
    print("\n=== Testing Message Handling ===")
    
    # First, find where Message is
    Message = None
    
    import_attempts = [
        ("fairlib", "Message"),
        ("fairlib.core", "Message"),
        ("fairlib.message", "Message"),
        ("fairlib.core.message", "Message"),
    ]
    
    for module_path, class_name in import_attempts:
        try:
            module = __import__(module_path, fromlist=[class_name])
            Message = getattr(module, class_name)
            print(f"✓ Found Message in {module_path}")
            break
        except:
            continue
    
    if Message is None:
        print("✗ Could not find Message class")
        print("\nCreating fallback Message class:")
        
        class Message:
            def __init__(self, role: str, content: str):
                self.role = role
                self.content = content
        
        print("✓ Fallback Message class created")
    
    # Test message creation
    try:
        msg = Message(role="system", content="Test message")
        print(f"✓ Message created: role={msg.role}")
    except Exception as e:
        print(f"✗ Message creation failed: {e}")

async def main():
    """Run all tests"""
    await test_imports()
    await test_configuration()
    await test_message_handling()
    await test_rag_components()
    await test_pipeline_creation()

if __name__ == "__main__":
    asyncio.run(main())