#!/usr/bin/env python3
"""
Script to update API keys in the FAIR-LLM configuration file.
This script provides a secure way to update API keys without manually editing the YAML file.
"""

import yaml
import os
import sys
from pathlib import Path
from typing import Dict, Any

CONFIG_FILE = Path("fairlib/config/settings.yml")

def load_config() -> Dict[str, Any]:
    """Load the current configuration from YAML file."""
    try:
        with open(CONFIG_FILE, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: Configuration file not found at {CONFIG_FILE}")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"Error: Invalid YAML in configuration file: {e}")
        sys.exit(1)

def save_config(config: Dict[str, Any]) -> None:
    """Save the configuration back to YAML file."""
    try:
        with open(CONFIG_FILE, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        print(f"Configuration updated successfully in {CONFIG_FILE}")
    except Exception as e:
        print(f"Error saving configuration: {e}")
        sys.exit(1)

def update_api_key(config: Dict[str, Any], key_name: str, new_value: str) -> None:
    """Update a specific API key in the configuration."""
    if 'api_keys' not in config:
        config['api_keys'] = {}
    
    config['api_keys'][key_name] = new_value
    print(f"Updated {key_name}")

def update_search_api_key(config: Dict[str, Any], new_value: str) -> None:
    """Update the Google CSE search API key."""
    if 'search_engine' not in config:
        config['search_engine'] = {}
    
    config['search_engine']['google_cse_search_api'] = new_value
    print("Updated google_cse_search_api")

def main():
    """Main function to handle API key updates."""
    if len(sys.argv) < 3:
        print("Usage: python update_api_keys.py <key_type> <new_value>")
        print("\nKey types:")
        print("  openai_api_key - Update OpenAI API key")
        print("  anthropic_api_key - Update Anthropic API key")
        print("  google_search_api - Update Google CSE Search API key")
        print("  all - Update all keys with new passwords")
        sys.exit(1)
    
    key_type = sys.argv[1]
    new_value = sys.argv[2]
    
    config = load_config()
    
    if key_type == "openai_api_key":
        update_api_key(config, "openai_api_key", new_value)
    elif key_type == "anthropic_api_key":
        update_api_key(config, "anthropic_api_key", new_value)
    elif key_type == "google_search_api":
        update_search_api_key(config, new_value)
    elif key_type == "all":
        # Update all keys with new passwords
        update_api_key(config, "openai_api_key", f"sk-proj-{new_value}")
        update_api_key(config, "anthropic_api_key", f"sk-ant-{new_value}")
        update_search_api_key(config, f"AIzaSy{new_value}")
    else:
        print(f"Unknown key type: {key_type}")
        sys.exit(1)
    
    save_config(config)

if __name__ == "__main__":
    main()
