# Ollama WolframGPT Setup Guide

This guide will help you set up Ollama with the gpt-oss-20b model for use with WolframGPT.

## Prerequisites

- Python 3.8+
- At least 8GB RAM (16GB+ recommended)
- 20GB+ free disk space
- Internet connection for model download

## Installation Steps

### 1. Install Ollama

**Linux/macOS:**
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

**Windows:**
Download and install from [ollama.ai](https://ollama.ai)

### 2. Start Ollama Service

```bash
ollama serve
```

This will start the Ollama service on `http://localhost:11434`

### 3. Pull the gpt-oss-20b Model

```bash
ollama pull gpt-oss-20b
```

This will download the model (approximately 20GB). The download time depends on your internet connection.

### 4. Verify Installation

```bash
# List available models
ollama list

# Test the model
ollama run gpt-oss-20b "Hello, how are you?"
```

### 5. Set Up Environment Variables (Optional)

Create a `.env` file in your project directory:

```bash
# WolframGPT Configuration
WOLFRAM_APP_ID=your_wolfram_app_id_here
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gpt-oss-20b
```

### 6. Install Python Dependencies

```bash
pip install streamlit python-dotenv requests
```

## Running the Demo

### Streamlit Demo

```bash
cd /path/to/fair_llm
streamlit run streamlit_demo_simple.py
```

### Test Integration

```bash
python3 test_ollama_integration.py
```

## Configuration Options

### Environment Variables

- `WOLFRAM_APP_ID`: Your Wolfram|Alpha API key
- `OLLAMA_BASE_URL`: Ollama server URL (default: http://localhost:11434)
- `OLLAMA_MODEL`: Model name to use (default: gpt-oss-20b)

### Model Parameters

You can adjust the following parameters in the `generate_response` function:

- `temperature`: Controls randomness (0.0-1.0)
- `max_length`: Maximum response length
- `timeout`: Request timeout in seconds

## Troubleshooting

### Common Issues

1. **"Could not connect to Ollama"**
   - Make sure Ollama is running: `ollama serve`
   - Check if the service is accessible: `curl http://localhost:11434/api/tags`

2. **"Model not found"**
   - Pull the model: `ollama pull gpt-oss-20b`
   - List available models: `ollama list`

3. **Slow responses**
   - The model is large and may take time to load
   - Consider using a GPU for faster inference
   - Reduce `max_length` parameter for faster responses

4. **Memory issues**
   - Ensure you have enough RAM (8GB+ minimum)
   - Close other applications to free up memory
   - Consider using a smaller model if available

### Performance Tips

1. **GPU Acceleration**: Ollama automatically uses GPU if available
2. **Model Caching**: The model stays in memory after first use
3. **Batch Processing**: Process multiple queries in sequence for better efficiency

## Alternative Models

If gpt-oss-20b is too large for your system, you can try:

```bash
# Smaller alternatives
ollama pull llama3.1:8b
ollama pull mistral:7b
ollama pull codellama:7b
```

Then update the `OLLAMA_MODEL` environment variable accordingly.

## API Usage

You can also use the WolframGPT functionality programmatically:

```python
from fairlib.utils.WolframGPT import chat_with_tools

# Simple math problem
response = chat_with_tools("What is the integral of x^2?")
print(response)

# General question
response = chat_with_tools("How are you today?")
print(response)
```

## Support

For issues with:
- **Ollama**: Check the [Ollama documentation](https://ollama.ai/docs)
- **WolframGPT**: Check the project repository
- **Wolfram|Alpha API**: Check the [Wolfram|Alpha API documentation](https://products.wolframalpha.com/api/)
