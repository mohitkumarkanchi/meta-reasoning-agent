import json
from pathlib import Path
from meta_reasoning_agent.models import TaskRequest
from meta_reasoning_agent.agent import MetaReasoningAgent

def load_tasks(filepath: Path):
    with open(filepath, "r") as f:
        data = json.load(f)
        return [TaskRequest(**item) for item in data]

def main():
    agent = MetaReasoningAgent()
    tasks = load_tasks(Path(__file__).parent / "data" / "synthetic_tasks.json")

    for task in tasks:
        result = agent.run(task)
        print(f"Task ID: {result.task_id}")
        print(f"Chosen Tool: {result.chosen_tool}")
        print(f"Reasoning: {result.reasoning}")
        print(f"Output: {result.output}")
        print("-" * 60)

if __name__ == "__main__":
    main()
