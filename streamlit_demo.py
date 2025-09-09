import streamlit as st
import sys
import os
from pathlib import Path

# Add the fair_llm directory to the Python path
sys.path.append(str(Path(__file__).parent))

try:
    from fairlib.utils.WolframGPT import chat_with_tools
except ImportError as e:
    st.error(f"Failed to import WolframGPT: {e}")
    st.stop()

# Configure Streamlit page
st.set_page_config(
    page_title="WolframGPT Demo",
    page_icon="🧮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border-left: 4px solid;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left-color: #2196f3;
    }
    .assistant-message {
        background-color: #f3e5f5;
        border-left-color: #9c27b0;
    }
    .wolfram-result {
        background-color: #fff3e0;
        border-left-color: #ff9800;
        font-family: monospace;
    }
    .stTextInput > div > div > input {
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False

# Header
st.markdown('<h1 class="main-header">🧮 WolframGPT Demo</h1>', unsafe_allow_html=True)
st.markdown("**Chat with an AI that can use Wolfram|Alpha for mathematical computations!**")

# Sidebar
with st.sidebar:
    st.header("📋 About")
    st.markdown("""
    This demo uses the **GPT-OSS-20B** model from Hugging Face to:
    
    - Answer general questions
    - Perform mathematical computations using Wolfram|Alpha
    - Solve equations, integrals, derivatives
    - Convert units and more!
    
    **Example queries:**
    - "What is the integral of x^2?"
    - "Solve 2x + 5 = 13"
    - "Convert 100 miles to kilometers"
    - "What is the derivative of sin(x)?"
    """)
    
    st.header("🔧 Settings")
    max_tokens = st.slider("Max Response Length", 100, 1000, 512)
    temperature = st.slider("Temperature (Creativity)", 0.0, 1.0, 0.7)
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Model loading status
if not st.session_state.model_loaded:
    with st.spinner("🔄 Loading GPT-OSS-20B model... This may take a moment on first run."):
        try:
            # Test if the model can be imported and used
            test_response = chat_with_tools("Hello, are you working?")
            st.session_state.model_loaded = True
            st.success("✅ Model loaded successfully!")
        except Exception as e:
            st.error(f"❌ Failed to load model: {e}")
            st.info("💡 Make sure you have the required dependencies installed and sufficient system resources.")
            st.stop()

# Chat interface
st.header("💬 Chat with WolframGPT")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show Wolfram result if available
        if message["role"] == "assistant" and "wolfram_result" in message:
            with st.expander("🔍 Wolfram|Alpha Result"):
                st.code(message["wolfram_result"])

# Chat input
if prompt := st.chat_input("Ask me anything! Try a math problem..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            try:
                response = chat_with_tools(prompt)
                st.markdown(response)
                
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})
                
            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; font-size: 0.9rem;'>
    <p>Powered by <strong>GPT-OSS-20B</strong> from Hugging Face and <strong>Wolfram|Alpha</strong></p>
    <p>Built with ❤️ using Streamlit</p>
</div>
""", unsafe_allow_html=True)