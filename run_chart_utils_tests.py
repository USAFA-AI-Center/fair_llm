#!/usr/bin/env python3
"""
Test runner for chart_utils.py unit tests.
Run this script to execute all unit tests for the chart_utils module.
"""

import sys
import os
import subprocess

def main():
    """Run the chart_utils unit tests."""
    print("Running chart_utils unit tests...")
    print("=" * 50)
    
    # Change to the fair_llm directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # Run the tests
    try:
        result = subprocess.run([
            sys.executable, "-m", "pytest", 
            "tests/utils/test_chart_utils.py", 
            "-v"
        ], capture_output=True, text=True, check=True)
        
        print(result.stdout)
        print("=" * 50)
        print("✅ All tests passed!")
        return 0
        
    except subprocess.CalledProcessError as e:
        print(e.stdout)
        if e.stderr:
            print("STDERR:", e.stderr)
        print("=" * 50)
        print("❌ Some tests failed!")
        return 1

if __name__ == "__main__":
    sys.exit(main())
