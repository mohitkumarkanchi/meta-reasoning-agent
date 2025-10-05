from meta_reasoning_agent.models import TaskRequest

class BaseToolService:
    def execute(self, task: TaskRequest) -> str:
        raise NotImplementedError()

class SupportToolService(BaseToolService):
    def execute(self, task: TaskRequest) -> str:
        desc = task.description.lower()
        if "urgent" in desc:
            return f"[SupportTool] Urgent issue resolved for task {task.task_id}"
        return f"[SupportTool] Support processed: {task.description}"

class AnalyticsToolService(BaseToolService):
    def execute(self, task: TaskRequest) -> str:
        return f"[AnalyticsTool] Analytics report generated for task {task.task_id}"

class DocumentToolService(BaseToolService):
    def execute(self, task: TaskRequest) -> str:
        return f"[DocumentTool] Document processed for task {task.task_id}"
