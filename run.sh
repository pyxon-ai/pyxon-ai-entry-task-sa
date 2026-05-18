#!/bin/bash
# Siyaq AI Startup Script

# Set terminal colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}===============================================${NC}"
echo -e "${GREEN}🧠 Siyaq AI (سِياق) - Advanced Arabic RAG System${NC}"
echo -e "${BLUE}===============================================${NC}"

# Check if venv directory exists
if [ ! -d "venv" ]; then
    echo -e "${RED}[Error] Virtual environment (venv) not found!${NC}"
    echo -e "Please create the virtual environment first by running:"
    echo -e "  python3 -m venv venv"
    echo -e "  source venv/bin/activate"
    echo -e "  pip install -r requirements.txt"
    exit 1
fi

echo -e "${BLUE}[*] Activating virtual environment...${NC}"
source venv/bin/activate

# Verify dependencies
python3 -c "import langchain_google_genai" &> /dev/null
if [ $? -ne 0 ]; then
    echo -e "${RED}[Error] Dependencies are not fully installed in venv!${NC}"
    echo -e "Installing/repairing requirements..."
    pip install -r requirements.txt
fi

echo -e "${GREEN}[✔] Environment activated successfully!${NC}"
echo -e "${BLUE}[*] Starting Streamlit application...${NC}"
echo -e "${BLUE}===============================================${NC}"

streamlit run app.py
