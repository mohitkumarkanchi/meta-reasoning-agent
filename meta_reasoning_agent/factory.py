from meta_reasoning_agent.tools import SupportToolService, AnalyticsToolService, DocumentToolService, BaseToolService

class ToolFactory:
    @staticmethod
    def get_tool_service(tool_name: str) -> BaseToolService:
        mapping = {
            "SupportTool": SupportToolService(),
            "AnalyticsTool": AnalyticsToolService(),
            "DocumentTool": DocumentToolService(),
        }
        return mapping.get(tool_name, SupportToolService())

