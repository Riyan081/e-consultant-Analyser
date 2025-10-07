#!/bin/bash

echo "========================================="
echo "eConsultation Analyzer v2.0 - Setup"
echo "========================================="
echo ""

echo "[1/3] Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed"
    echo "Please install Python 3.8+ from https://python.org"
    exit 1
fi

python3 --version

echo ""
echo "[2/3] Installing dependencies..."
pip3 install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install dependencies"
    exit 1
fi

echo ""
echo "[3/3] Starting the application..."
echo ""
echo "========================================="
echo "Opening eConsultation Analyzer..."
echo "========================================="
echo ""
echo "The app will open in your browser at:"
echo "http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the application"
echo "========================================="
echo ""

python3 -m streamlit run complete_app.py

echo ""
echo "Application stopped."