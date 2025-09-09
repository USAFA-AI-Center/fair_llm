#!/usr/bin/env python3
"""
Demo script for Ollama WolframGPT integration
"""

import sys
import os
from pathlib import Path

# Add the fair_llm directory to the Python path
sys.path.append(str(Path(__file__).parent))

def main():
    """Interactive demo of Ollama WolframGPT"""
    print("🧮 Ollama WolframGPT Demo")
    print("=" * 50)
    print("This demo shows how to use Ollama's gpt-oss-20b with Wolfram|Alpha")
    print("Make sure Ollama is running with the gpt-oss-20b model for full functionality")
    print("=" * 50)
    
    try:
        from fairlib.utils.WolframGPT import chat_with_tools, interpret_user_input
        
        # Demo queries
        demo_queries = [
            "Hello, how are you?",
            "What is 2 + 2?",
            "What is the derivative of x^2?",
            "Convert 100 miles to kilometers",
            "Solve the equation 2x + 5 = 13"
        ]
        
        print("\n🚀 Running demo queries...")
        print("-" * 50)
        
        for i, query in enumerate(demo_queries, 1):
            print(f"\n{i}. Query: {query}")
            print("-" * 30)
            
            # Get response
            result = chat_with_tools(query)
            
            if isinstance(result, dict):
                print(f"🤖 Response: {result['response']}")
                print(f"📊 Query Type: {result['query_type']}")
                print(f"📊 Confidence: {result['confidence']:.2f}")
                
                if result['requires_wolfram']:
                    print(f"🧮 Wolfram Query: {result['wolfram_query']}")
                    print(f"🧮 Wolfram Result: {result['wolfram_result']}")
                    
                    # Show LaTeX-only mathematical solution
                    if result.get('final_answer'):
                        print(f"📐 Final Answer (LaTeX): {result['final_answer']}")
                    
                    if result.get('latex_steps'):
                        print("📐 Step-by-Step LaTeX Solution:")
                        for i, latex_step in enumerate(result['latex_steps'], 1):
                            if latex_step.strip():
                                print(f"   Step {i}: {latex_step}")
                    
                    if result['latex_expressions']:
                        print(f"📐 All LaTeX Expressions: {result['latex_expressions']}")
            else:
                print(f"🤖 Response: {result}")
            
            print("-" * 30)
        
        print("\n✅ Demo completed!")
        print("\n💡 To run your own queries:")
        print("   python3 -c \"from fairlib.utils.WolframGPT import chat_with_tools; print(chat_with_tools('Your question here'))\"")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure you're running this from the fair_llm directory")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
st