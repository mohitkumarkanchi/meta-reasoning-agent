# Meta-Reasoning Tool Selection Agent

This project demonstrates realistic tool selection via meta-reasoning using LangChain, LangGraph, and Ollama-hosted LLaMA 3.2.

## Features

- Rich task data model with Pydantic for task and result typing  
- Service layer implementing different tool services with Factory pattern  
- Stateful meta-reasoning via LangChain, LangGraph, and Ollama LLaMA 3.2  
- Synthetic real-world task data in JSON format  
- Modular subdirectory architecture for scalability  

## Quickstart

1. Clone this repo.  
2. Create virtual env and install dependencies:  
   `pip install -r requirements.txt`  
3. Run the agent simulation:  
   `python scripts/run_agent.py`  
4. Modify synthetic tasks in `data/synthetic_tasks.json` to test with new inputs.  

---
