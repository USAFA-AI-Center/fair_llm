import os, json, requests, re
from dotenv import load_dotenv

load_dotenv()
WOLFRAM_APP_ID = os.getenv("WOLFRAM_APP_ID", "Y6ERKQT676")

# Ollama configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:20b")

# --- LaTeX and Math Formatting Functions ---

def detect_math_expressions(text: str) -> list:
    """
    Detect mathematical expressions in text that should be formatted as LaTeX.
    """
    math_patterns = [
        r'\b\d+\s*[+\-*/]\s*\d+\b',  # Basic arithmetic
        r'\b\w+\s*[+\-*/]\s*\w+\b',  # Variable arithmetic
        r'\b\w+\^\d+\b',  # Powers
        r'\b\w+\^\{\w+\}\b',  # Powers with braces
        r'\b\w+\([^)]+\)\b',  # Functions
        r'\b\w+\s*=\s*\w+\b',  # Equations
        r'\b\w+\s*=\s*\d+\b',  # Simple equations
        r'\b\w+\s*=\s*[^=]+\b',  # Complex equations
        r'\b\w+\s*[<>≤≥]\s*\w+\b',  # Inequalities
        r'\b\w+\s*[<>≤≥]\s*\d+\b',  # Inequalities with numbers
    ]
    
    expressions = []
    for pattern in math_patterns:
        matches = re.finditer(pattern, text)
        for match in matches:
            expressions.append({
                'text': match.group(),
                'start': match.start(),
                'end': match.end(),
                'pattern': pattern
            })
    
    return expressions

def format_math_to_latex(text: str) -> str:
    """
    Convert mathematical expressions in text to LaTeX format.
    """
    # Common mathematical function mappings
    function_mappings = {
        'sin': r'\sin',
        'cos': r'\cos',
        'tan': r'\tan',
        'log': r'\log',
        'ln': r'\ln',
        'sqrt': r'\sqrt',
        'pi': r'\pi',
        'infinity': r'\infty',
        'alpha': r'\alpha',
        'beta': r'\beta',
        'gamma': r'\gamma',
        'delta': r'\delta',
        'theta': r'\theta',
        'lambda': r'\lambda',
        'mu': r'\mu',
        'sigma': r'\sigma',
        'phi': r'\phi',
        'omega': r'\omega'
    }
    
    # Replace common functions
    for func, latex in function_mappings.items():
        text = re.sub(r'\b' + func + r'\b', latex, text)
    
    # Handle powers - convert x^2 to x^{2} or x^y to x^{y}
    text = re.sub(r'(\w+)\^(\w+)', r'\1^{\2}', text)
    
    # Handle fractions - convert a/b to \frac{a}{b}
    text = re.sub(r'(\w+)/(\w+)', r'\\frac{\1}{\2}', text)
    
    # Handle square roots - convert sqrt(x) to \sqrt{x}
    text = re.sub(r'sqrt\(([^)]+)\)', r'\\sqrt{\1}', text)
    
    # Handle integrals - convert integral(f(x), x, a, b) to \int_a^b f(x) dx
    text = re.sub(r'integral\(([^,]+),\s*(\w+),\s*([^,]+),\s*([^)]+)\)', 
                  r'\\int_{\3}^{\4} \1 d\2', text)
    
    # Handle derivatives - convert derivative(f(x), x) to \frac{d}{dx}f(x)
    text = re.sub(r'derivative\(([^,]+),\s*(\w+)\)', r'\\frac{d}{d\2}\1', text)
    
    return text

def extract_latex_from_wolfram(wolfram_result: str) -> str:
    """
    Extract and format LaTeX expressions from Wolfram|Alpha results.
    """
    # Wolfram often returns results in formats that can be converted to LaTeX
    result = wolfram_result
    
    # Handle common Wolfram output patterns
    # Convert "x^2" to "x^{2}"
    result = re.sub(r'(\w+)\^(\d+)', r'\1^{\2}', result)
    
    # Convert "x^y" to "x^{y}"
    result = re.sub(r'(\w+)\^(\w+)', r'\1^{\2}', result)
    
    # Convert fractions like "1/2" to "\frac{1}{2}"
    result = re.sub(r'(\d+)/(\d+)', r'\\frac{\1}{\2}', result)
    
    # Convert "sqrt(x)" to "\sqrt{x}"
    result = re.sub(r'sqrt\(([^)]+)\)', r'\\sqrt{\1}', result)
    
    # Convert "pi" to "\pi"
    result = re.sub(r'\bpi\b', r'\\pi', result)
    
    # Convert "e" to "e" (Euler's number)
    result = re.sub(r'\be\b', r'e', result)
    
    return result

# --- Tool: Wolfram|Alpha Short Answers API ---
def wolfram_short_answer(query: str) -> str:
    """
    Calls Wolfram|Alpha's Short Answers API for concise, computable results.
    Good for math, unit conversions, facts that should be exact.
    """
    url = "https://api.wolframalpha.com/v1/result"
    params = {"appid": WOLFRAM_APP_ID, "i": query}
    r = requests.get(url, params=params, timeout=20)
    if r.status_code == 200:
        return r.text.strip()
    # Fallback to Spoken or Full if Short Answer fails:
    url_spoken = "https://api.wolframalpha.com/v1/spoken"
    r2 = requests.get(url_spoken, params={"appid": WOLFRAM_APP_ID, "i": query}, timeout=20)
    return r2.text.strip() if r2.status_code == 200 else f"[Wolfram error {r.status_code}] {r.text}"

# --- Wolfram|Alpha integration functions ---

def generate_response(prompt: str, max_length: int = 512, temperature: float = 0.7) -> str:
    """
    Generate a response using Ollama's gpt-oss:20b model with fallback.
    """
    try:
        # Prepare the request payload for Ollama
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_length,
                "stop": ["</s>", "\n\n\n"]
            }
        }
        
        # Make request to Ollama API
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            return result.get("response", "").strip()
        else:
            return f"Error: Ollama API returned status {response.status_code}: {response.text}"
            
    except requests.exceptions.ConnectionError:
        # Fallback to simple rule-based responses when Ollama is not available
        return generate_fallback_response(prompt)
    except requests.exceptions.Timeout:
        return "Error: Request to Ollama timed out. The model might be taking too long to respond."
    except Exception as e:
        return f"Error generating response: {str(e)}"

def generate_fallback_response(prompt: str) -> str:
    """
    Generate a simple fallback response when Ollama is not available.
    """
    prompt_lower = prompt.lower()
    
    # Simple rule-based responses for common queries
    if "hello" in prompt_lower or "hi" in prompt_lower:
        return "Hello! I'm WolframGPT, but I'm currently running in fallback mode because Ollama is not available. Please install and start Ollama with the gpt-oss:20b model to get full AI capabilities."
    
    elif "how are you" in prompt_lower:
        return "I'm running in fallback mode because Ollama is not connected. To get full AI capabilities, please ensure Ollama is running with the gpt-oss:20b model."
    
    elif "wolfram" in prompt_lower or "math" in prompt_lower or "calculate" in prompt_lower:
        return "I can help with mathematical queries using Wolfram|Alpha, but I need Ollama running with gpt-oss:20b for proper AI interpretation. Please set up Ollama to get the full experience."
    
    else:
        return "I'm currently running in fallback mode because Ollama is not available. Please install and start Ollama with the gpt-oss:20b model to get full AI capabilities. For now, I can only provide basic responses."

def interpret_user_input(user_input: str) -> dict:
    """
    Use gpt-oss:20b to translate user queries into optimal Wolfram|Alpha format.
    gpt-oss:20b's role: Translation and analysis, NOT solving mathematical problems.
    """
    interpretation_prompt = f"""
You are a specialized AI translator that converts user queries into optimal Wolfram|Alpha queries.
Your job is to TRANSLATE and ANALYZE, NOT to solve mathematical problems.

User query: "{user_input}"

Analyze this query and provide a JSON response with the following structure:
{{
    "requires_wolfram": true/false,
    "query_type": "mathematical" | "conversion" | "factual" | "general" | "algebraic" | "calculus" | "statistics" | "geometry",
    "interpreted_query": "the OPTIMIZED Wolfram|Alpha query if requires_wolfram is true, otherwise null",
    "confidence": 0.0-1.0,
    "reasoning": "explanation of why this needs Wolfram|Alpha and how you translated it",
    "math_expressions": ["list of mathematical expressions found in the query"],
    "expected_output_type": "number" | "equation" | "graph" | "text" | "mixed",
    "complexity": "simple" | "moderate" | "complex",
    "translation_notes": "notes about how you translated the query for Wolfram|Alpha"
}}

IMPORTANT: You are NOT solving the problem. You are translating the user's intent into the best possible Wolfram|Alpha query.

Examples:
- "What is 2+2?" -> {{"requires_wolfram": true, "query_type": "mathematical", "interpreted_query": "2+2", "confidence": 0.95, "reasoning": "Simple arithmetic that Wolfram can compute", "math_expressions": ["2+2"], "expected_output_type": "number", "complexity": "simple", "translation_notes": "Direct translation - Wolfram handles basic arithmetic"}}
- "How are you?" -> {{"requires_wolfram": false, "query_type": "general", "interpreted_query": null, "confidence": 0.9, "reasoning": "General conversational query, no computation needed", "math_expressions": [], "expected_output_type": "text", "complexity": "simple", "translation_notes": "No translation needed - conversational query"}}
- "Convert 100 miles to km" -> {{"requires_wolfram": true, "query_type": "conversion", "interpreted_query": "100 miles to kilometers", "confidence": 0.9, "reasoning": "Unit conversion that Wolfram excels at", "math_expressions": ["100 miles"], "expected_output_type": "number", "complexity": "simple", "translation_notes": "Standardized unit conversion format for Wolfram"}}
- "Find the derivative of x^2 + 3x + 1" -> {{"requires_wolfram": true, "query_type": "calculus", "interpreted_query": "derivative of x^2 + 3x + 1", "confidence": 0.95, "reasoning": "Calculus computation that Wolfram can solve", "math_expressions": ["x^2 + 3x + 1", "derivative"], "expected_output_type": "equation", "complexity": "moderate", "translation_notes": "Clear derivative request format for Wolfram"}}
- "Solve 2x + 5 = 13" -> {{"requires_wolfram": true, "query_type": "algebraic", "interpreted_query": "solve 2x + 5 = 13", "confidence": 0.9, "reasoning": "Algebraic equation that Wolfram can solve", "math_expressions": ["2x + 5 = 13"], "expected_output_type": "equation", "complexity": "simple", "translation_notes": "Explicit solve command for Wolfram"}}

Response (JSON only):
"""
    
    response = generate_response(interpretation_prompt, max_length=400, temperature=0.2)
    
    try:
        # Try to extract JSON from the response
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group())
        else:
            # Fallback if JSON parsing fails
            return {
                "requires_wolfram": should_use_wolfram(user_input),
                "query_type": "general",
                "interpreted_query": user_input if should_use_wolfram(user_input) else None,
                "confidence": 0.5,
                "reasoning": "Fallback analysis - JSON parsing failed",
                "math_expressions": detect_math_expressions(user_input),
                "expected_output_type": "text",
                "complexity": "simple",
                "translation_notes": "Fallback translation - using original query"
            }
    except Exception as e:
        # Fallback if JSON parsing fails
        return {
            "requires_wolfram": should_use_wolfram(user_input),
            "query_type": "general", 
            "interpreted_query": user_input if should_use_wolfram(user_input) else None,
            "confidence": 0.5,
            "reasoning": f"Fallback analysis - Error: {str(e)}",
            "math_expressions": detect_math_expressions(user_input),
            "expected_output_type": "text",
            "complexity": "simple",
            "translation_notes": "Fallback translation - using original query due to error"
        }

def interpret_wolfram_result(wolfram_result: str, original_query: str, interpretation: dict = None) -> dict:
    """
    Use gpt-oss:20b to provide LaTeX-only mathematical solutions.
    Output should be pure LaTeX format for mathematical expressions.
    """
    # Extract LaTeX from Wolfram result
    latex_result = extract_latex_from_wolfram(wolfram_result)
    
    interpretation_prompt = f"""
You are a mathematical assistant that outputs ONLY LaTeX format for mathematical solutions.
Your job is to convert Wolfram's results into clean LaTeX expressions.

Original user query: "{original_query}"
Wolfram|Alpha result: "{wolfram_result}"
LaTeX formatted result: "{latex_result}"

Provide ONLY LaTeX mathematical expressions with the following structure:
{{
    "final_answer": "the final answer in LaTeX format only",
    "latex_steps": ["LaTeX step 1", "LaTeX step 2", "LaTeX step 3", ...],
    "latex_expressions": ["all LaTeX expressions to display"]
}}

IMPORTANT: 
- Output ONLY LaTeX mathematical expressions
- No explanatory text, just pure LaTeX
- Each step should be a valid LaTeX expression
- Final answer should be the clean LaTeX result

Response (JSON only):
"""
    
    response = generate_response(interpretation_prompt, max_length=600, temperature=0.3)
    
    try:
        # Try to extract JSON from the response
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            # Ensure required fields exist
            result.setdefault("final_answer", latex_result if latex_result else wolfram_result)
            result.setdefault("latex_steps", [])
            result.setdefault("latex_expressions", [latex_result] if latex_result else [])
            return result
        else:
            # Fallback if JSON parsing fails
            return {
                "final_answer": latex_result if latex_result else wolfram_result,
                "latex_steps": [],
                "latex_expressions": [latex_result] if latex_result else []
            }
    except Exception as e:
        # Fallback if JSON parsing fails
        return {
            "final_answer": latex_result if latex_result else wolfram_result,
            "latex_steps": [],
            "latex_expressions": [latex_result] if latex_result else []
        }

def should_use_wolfram(user_message: str) -> bool:
    """
    Determine if the user message requires Wolfram|Alpha computation.
    """
    wolfram_keywords = [
        "integrate", "derivative", "solve", "calculate", "compute", "math", 
        "equation", "function", "graph", "plot", "convert", "unit", "formula",
        "algebra", "calculus", "statistics", "probability", "matrix", "vector"
    ]
    
    message_lower = user_message.lower()
    return any(keyword in message_lower for keyword in wolfram_keywords)

def extract_wolfram_query(user_message: str) -> str:
    """
    Extract or construct a Wolfram|Alpha query from the user message.
    """
    # For now, use the user message directly as the query
    # In a more sophisticated implementation, you could parse and reformat the query
    return user_message

def chat_with_tools(user_message: str) -> dict:
    """
    Uses gpt-oss:20b to translate user queries to Wolfram|Alpha and interpret results with LaTeX formatting.
    gpt-oss:20b's role: Translation and interpretation, NOT solving mathematical problems.
    """
    # Step 1: gpt-oss:20b translates the user's input into optimal Wolfram|Alpha format
    interpretation = interpret_user_input(user_message)
    
    if interpretation["requires_wolfram"]:
        # Step 2: Use Wolfram|Alpha with the translated query (Wolfram does the solving)
        wolfram_query = interpretation["interpreted_query"] or user_message
        wolfram_result = wolfram_short_answer(wolfram_query)
        
        # Step 3: gpt-oss:20b interprets and explains Wolfram's result with LaTeX formatting
        interpreted_result = interpret_wolfram_result(wolfram_result, user_message, interpretation)
        
        # Step 4: Create a LaTeX-only response
        final_prompt = f"""You are a mathematical assistant that outputs ONLY LaTeX format.

User asked: "{user_message}"
Wolfram|Alpha solved it and returned: "{wolfram_result}"

LaTeX details:
- Final answer: {interpreted_result.get("final_answer", "")}
- LaTeX steps: {interpreted_result.get("latex_steps", [])}
- All LaTeX expressions: {interpreted_result.get("latex_expressions", [])}

Provide ONLY the mathematical solution in LaTeX format:
1. Show the final answer in LaTeX
2. Include step-by-step LaTeX expressions if available
3. Output pure LaTeX, no explanatory text
4. Make it clean and mathematical

Response (LaTeX only):"""
        
        response = generate_response(final_prompt, max_length=800, temperature=0.4)
        
        # Return LaTeX-focused response dictionary
        return {
            "response": response,
            "wolfram_query": wolfram_query,
            "wolfram_result": wolfram_result,
            "interpretation": interpretation,
            "final_answer": interpreted_result.get("final_answer", ""),
            "latex_steps": interpreted_result.get("latex_steps", []),
            "latex_expressions": interpreted_result.get("latex_expressions", []),
            "requires_wolfram": True,
            "query_type": interpretation["query_type"],
            "confidence": interpretation["confidence"]
        }
    else:
        # Answer directly without Wolfram|Alpha (conversational queries)
        direct_prompt = f"""You are a helpful AI assistant. A user asked: "{user_message}"

This is a conversational query that doesn't require mathematical computation.
Provide a clean, direct response to their question.

Response:"""
        
        response = generate_response(direct_prompt, max_length=512, temperature=0.7)
        
        # Return response dictionary for consistency
        return {
            "response": response,
            "wolfram_query": None,
            "wolfram_result": None,
            "interpretation": interpretation,
            "final_answer": None,
            "latex_steps": [],
            "latex_expressions": [],
            "requires_wolfram": False,
            "query_type": interpretation["query_type"],
            "confidence": interpretation["confidence"]
        }


if __name__ == "__main__":
    # Demo prompts
    print("=== WolframGPT Demo ===")
    
    demo_queries = [
        "Compute the integral of sin(x)^3 from 0 to pi.",
        "What is the derivative of x^x?",
        "Solve 2x + 5 = 13",
        "Convert 100 miles to kilometers"
    ]
    
    for query in demo_queries:
        print(f"\nQuery: {query}")
        print("-" * 50)
        result = chat_with_tools(query)
        
        if isinstance(result, dict):
            print(f"Response: {result['response']}")
            if result['requires_wolfram']:
                print(f"Wolfram Query: {result['wolfram_query']}")
                print(f"Wolfram Result: {result['wolfram_result']}")
                print(f"LaTeX Expressions: {result['latex_expressions']}")
                print(f"Query Type: {result['query_type']}")
                print(f"Confidence: {result['confidence']}")
        else:
            print(f"Response: {result}")
        print("-" * 50)
