#!/bin/bash
# FAIR LLM Assistant - Setup Script

echo "======================================"
echo "FAIR LLM Assistant Setup"
echo "======================================"

# Check if docker compose is installed
if ! command -v docker compose &> /dev/null; then
    echo "Error: docker compose is not installed"
    exit 1
fi

# Start the services
echo ""
echo "Starting services..."
docker compose up -d

# Wait for services to be ready
echo ""
echo "Waiting for services to initialize..."
echo -n "Starting pipelines"
for i in {1..30}; do
    if curl -s http://localhost:9099/health > /dev/null 2>&1; then
        echo " ✓"
        break
    fi
    echo -n "."
    sleep 2
done

echo -n "Starting OpenWebUI"
for i in {1..30}; do
    if curl -s http://localhost:8080/health > /dev/null 2>&1; then
        echo " ✓"
        break
    fi
    echo -n "."
    sleep 2
done

# Extra wait to ensure database is initialized
sleep 5

# Run initialization
echo ""
echo "Configuring admin account and pipeline connection..."
docker exec openwebui python /app/init_openwebui.py

# Display status
echo ""
echo "======================================"
echo "Setup Complete!"
echo "======================================"
echo ""
echo "Access your FAIR LLM Assistant at:"
echo "  http://localhost:3000"
echo ""
echo "Default admin credentials:"
echo "  Email: admin@admin.com"
echo "  Password: admin"