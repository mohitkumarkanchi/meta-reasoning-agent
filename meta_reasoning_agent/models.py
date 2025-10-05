from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class TaskRequest(BaseModel):
    task_id: int
    user_id: int
    task_type: str = Field(..., description="Type of task: support, analytics or document")
    description: str
    metadata: Optional[Dict[str, Any]] = None

class TaskResult(BaseModel):
    task_id: int
    chosen_tool: str
    reasoning: str
    output: str
