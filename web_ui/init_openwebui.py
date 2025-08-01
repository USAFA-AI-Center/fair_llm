#!/usr/bin/env python3
"""
OpenWebUI Initialization Script
Automatically configures admin user and pipeline connection
"""

import requests
import time
import os
import sqlite3
import json
import sys

# Configuration
OPENWEBUI_URL = "http://localhost:8080"  # Inside container, it's always 8080
PIPELINE_URL = os.getenv("OPENAI_API_BASE_URL", "http://pipelines:9099/v1")
PIPELINE_API_KEY = os.getenv("OPENAI_API_KEY", "0p3n-w3bu!")
DEFAULT_ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "admin@admin.com")
DEFAULT_ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin")
DEFAULT_ADMIN_NAME = os.getenv("ADMIN_NAME", "Admin")

def log(message):
    """Simple logging with timestamp"""
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")

def wait_for_openwebui(url, max_attempts=30):
    """Wait for OpenWebUI to be ready"""
    log(f"Waiting for OpenWebUI at {url}")
    
    for i in range(max_attempts):
        try:
            response = requests.get(f"{url}/health", timeout=5)
            if response.status_code == 200:
                log("OpenWebUI is ready!")
                return True
        except requests.exceptions.RequestException:
            pass
        
        # Also try the auth endpoint
        try:
            response = requests.get(f"{url}/api/v1/auths", timeout=5)
            if response.status_code in [200, 401]:
                log("OpenWebUI is ready!")
                return True
        except requests.exceptions.RequestException:
            pass
            
        log(f"Waiting for OpenWebUI... ({i+1}/{max_attempts})")
        time.sleep(2)
    
    return False

def check_admin_exists():
    """Check if admin user already exists via database"""
    db_path = "/app/backend/data/webui.db"
    
    if not os.path.exists(db_path):
        log("Database not found, admin doesn't exist yet")
        return False
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Check if user table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='user'")
        if not cursor.fetchone():
            conn.close()
            return False
        
        # Check if admin exists
        cursor.execute("SELECT COUNT(*) FROM user WHERE role = 'admin'")
        admin_count = cursor.fetchone()[0]
        conn.close()
        
        if admin_count > 0:
            log("Admin user already exists")
            return True
            
    except Exception as e:
        log(f"Database check error: {e}")
    
    return False

def create_admin_user():
    """Create the admin user"""
    log("Creating admin user...")
    
    admin_data = {
        "name": DEFAULT_ADMIN_NAME,
        "email": DEFAULT_ADMIN_EMAIL,
        "password": DEFAULT_ADMIN_PASSWORD,
        "role": "admin"
    }
    
    try:
        response = requests.post(
            f"{OPENWEBUI_URL}/api/v1/auths/signup",
            json=admin_data,
            timeout=10
        )
        
        if response.status_code == 200:
            log("Admin user created successfully!")
            log(f"  Email: {DEFAULT_ADMIN_EMAIL}")
            log(f"  Password: {DEFAULT_ADMIN_PASSWORD}")
            log("  ⚠️  IMPORTANT: Change the admin password after first login!")
            return response.json().get("token")
        else:
            log(f"Failed to create admin: {response.status_code} - {response.text}")
            
    except Exception as e:
        log(f"Error creating admin: {e}")
    
    return None

def configure_pipeline_connection(token):
    """Configure the pipeline connection"""
    log("Configuring pipeline connection...")
    
    headers = {"Authorization": f"Bearer {token}"}
    
    # First, get current config
    try:
        response = requests.get(
            f"{OPENWEBUI_URL}/api/v1/configs",
            headers=headers,
            timeout=10
        )
        
        if response.status_code == 200:
            log("Retrieved current configuration")
        
    except Exception as e:
        log(f"Error getting config: {e}")
    
    # Configure OpenAI API settings (which will point to our pipeline)
    openai_config = {
        "ENABLE_OPENAI_API": True,
        "OPENAI_API_BASE_URL": PIPELINE_URL,
        "OPENAI_API_KEY": PIPELINE_API_KEY,
        "DEFAULT_MODELS": "ai_pipeline_system.fair-library-assistant-rag"
    }
    
    try:
        # Update each configuration item
        for key, value in openai_config.items():
            response = requests.post(
                f"{OPENWEBUI_URL}/api/v1/configs/update",
                headers=headers,
                json={
                    "key": key,
                    "value": value
                },
                timeout=10
            )
            
            if response.status_code == 200:
                log(f"  ✓ Set {key}")
            else:
                log(f"  ✗ Failed to set {key}: {response.status_code}")
                
    except Exception as e:
        log(f"Error configuring pipeline: {e}")

def verify_pipeline_connection(token):
    """Verify the pipeline is accessible"""
    log("Verifying pipeline connection...")
    
    headers = {"Authorization": f"Bearer {token}"}
    
    try:
        # Try to list models
        response = requests.get(
            f"{OPENWEBUI_URL}/api/v1/models",
            headers=headers,
            timeout=10
        )
        
        if response.status_code == 200:
            models = response.json()
            log(f"✓ Pipeline connection verified! Found {len(models)} models")
            for model in models:
                log(f"  - {model.get('id', 'unknown')}")
        else:
            log(f"✗ Could not verify pipeline connection: {response.status_code}")
            
    except Exception as e:
        log(f"Error verifying connection: {e}")

def main():
    """Main initialization process"""
    log("=== OpenWebUI Initialization Started ===")
    
    # Wait for OpenWebUI to be ready
    if not wait_for_openwebui(OPENWEBUI_URL):
        log("ERROR: OpenWebUI failed to start!")
        sys.exit(1)
    
    # Small delay to ensure database is fully initialized
    time.sleep(3)
    
    # Check if admin already exists
    if check_admin_exists():
        log("Initialization already complete - admin exists")
        # Could still verify/update pipeline connection here if needed
        return
    
    # Create admin user
    token = create_admin_user()
    if not token:
        log("ERROR: Failed to create admin user!")
        sys.exit(1)
    
    # Configure pipeline connection
    configure_pipeline_connection(token)
    
    # Verify everything is working
    verify_pipeline_connection(token)
    
    log("=== Initialization Complete ===")
    log("")
    log("🚀 OpenWebUI is ready to use!")
    log(f"   URL: http://localhost:3000")
    log(f"   Admin Email: {DEFAULT_ADMIN_EMAIL}")
    log(f"   Admin Password: {DEFAULT_ADMIN_PASSWORD}")
    log("")
    log("⚠️  IMPORTANT: Change the admin password after first login!")
    log("")

if __name__ == "__main__":
    main()