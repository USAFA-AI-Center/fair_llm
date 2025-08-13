#!/usr/bin/env python3
"""
Test runner script for the fair_llm project.

This script provides a convenient way to run tests for the project.
"""

import sys
import os
import subprocess
import argparse
from pathlib import Path


def run_tests(test_path=None, verbose=False, coverage=False):
    """
    Run tests using pytest.
    
    Args:
        test_path: Specific test path to run, or None for all tests
        verbose: Whether to run tests in verbose mode
        coverage: Whether to run with coverage reporting
    """
    # Get the project root directory
    project_root = Path(__file__).parent
    
    # Build pytest command
    cmd = [sys.executable, "-m", "pytest"]
    
    if verbose:
        cmd.append("-v")
    
    if coverage:
        cmd.extend(["--cov=modules", "--cov=core", "--cov-report=term-missing"])
    
    if test_path:
        cmd.append(str(test_path))
    else:
        cmd.append("tests/")
    
    # Add project root to Python path
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{project_root}:{env.get('PYTHONPATH', '')}"
    
    print(f"Running tests with command: {' '.join(cmd)}")
    print(f"Project root: {project_root}")
    print("-" * 50)
    
    try:
        result = subprocess.run(cmd, cwd=project_root, env=env, check=False)
        return result.returncode
    except Exception as e:
        print(f"Error running tests: {e}")
        return 1


def main():
    """Main function to parse arguments and run tests."""
    parser = argparse.ArgumentParser(description="Run tests for the fair_llm project")
    parser.add_argument(
        "test_path", 
        nargs="?", 
        help="Specific test file or directory to run (e.g., tests/modules/action/tools/)"
    )
    parser.add_argument(
        "-v", "--verbose", 
        action="store_true", 
        help="Run tests in verbose mode"
    )
    parser.add_argument(
        "--coverage", 
        action="store_true", 
        help="Run tests with coverage reporting"
    )
    
    args = parser.parse_args()
    
    # Convert test_path to Path object if provided
    test_path = None
    if args.test_path:
        test_path = Path(args.test_path)
        if not test_path.exists():
            print(f"Error: Test path '{test_path}' does not exist.")
            return 1
    
    return run_tests(test_path, args.verbose, args.coverage)


if __name__ == "__main__":
    sys.exit(main())
