# WolframGPT Streamlit Demo

A user-friendly chat interface for interacting with WolframGPT, which uses the GPT-OSS-20B model from Hugging Face combined with Wolfram|Alpha for mathematical computations.

## Features

- 🧮 **Mathematical Computations**: Automatically uses Wolfram|Alpha for math problems
- 💬 **Chat Interface**: Clean, modern chat UI with message history
- 🔄 **Real-time Responses**: Interactive chat experience
- 📱 **Responsive Design**: Works on desktop and mobile
- ⚙️ **Customizable Settings**: Adjust response length and creativity

## Installation

1. Install the required dependencies:
```bash
pip install -r streamlit_requirements.txt
```

2. Set up your environment variables (create a `.env` file):
```
WOLFRAM_APP_ID=your_wolfram_app_id_here
```

## Running the Demo

```bash
streamlit run streamlit_demo.py
```

The demo will open in your browser at `http://localhost:8501`

## Usage

1. **General Questions**: Ask any question and get AI-powered responses
2. **Math Problems**: Ask mathematical questions like:
   - "What is the integral of x^2?"
   - "Solve 2x + 5 = 13"
   - "What is the derivative of sin(x)?"
   - "Convert 100 miles to kilometers"

3. **Settings**: Use the sidebar to adjust:
   - Response length (max tokens)
   - Temperature (creativity level)
   - Clear chat history

## Example Queries

- **Calculus**: "Compute the integral of sin(x)^3 from 0 to pi"
- **Algebra**: "Solve the equation x^2 + 5x + 6 = 0"
- **Unit Conversion**: "Convert 25 Celsius to Fahrenheit"
- **Statistics**: "What is the mean of [1, 2, 3, 4, 5]?"
- **General**: "Explain quantum computing in simple terms"

## Technical Details

- **Model**: GPT-OSS-20B from Hugging Face
- **Math Engine**: Wolfram|Alpha API
- **Framework**: Streamlit
- **Language**: Python

## Troubleshooting

- **Model Loading**: The first run may take time to download the model (~9GB)
- **Memory**: Ensure you have sufficient RAM/VRAM for the model
- **API Key**: Make sure your Wolfram|Alpha API key is set correctly

## Requirements

- Python 3.8+
- 16GB+ RAM recommended
- GPU with 16GB+ VRAM (optional, for faster inference)
