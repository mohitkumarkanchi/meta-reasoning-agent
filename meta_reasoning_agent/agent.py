from typing import TypedDict

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
from langgraph.graph import StateGraph, START, END

from meta_reasoning_agent.models import TaskRequest, TaskResult
from meta_reasoning_agent.factory import ToolFactory


# -----------------------------
#   MetaState Declaration
# -----------------------------
class MetaState(TypedDict):
    task_request: TaskRequest
    chosen_tool: str
    reasoning: str
    output: str


# -----------------------------
#   MetaReasoningAgent Class
# -----------------------------
class MetaReasoningAgent:
    """
    MetaReasoningAgent:
    A multi-step reasoning agent that:
      1. Selects the most suitable tool for a given task using an LLM.
      2. Executes the tool and returns results with reasoning trace.
    """

    def __init__(self):
        # Initialize core modules
        self.llm = ChatOllama(model="llama3.2:latest", temperature=0.5, top_p=0.9)
        self.memory = ConversationBufferMemory(memory_key="chat_history")

        # Build task state graph
        self.graph = StateGraph(MetaState)
        self._setup_prompt()
        self._setup_graph()

    # -----------------------------
    #   Internal Setup Functions
    # -----------------------------
    def _setup_prompt(self):
        """Defines the meta-reasoning prompt used for tool selection."""
        self.meta_reasoning_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an AI agent selecting the best tool given context and prior conversation."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "Task description: {description}"),
            ("human", "Metadata: {metadata}"),
            ("human", "Choose the best tool from SupportTool, AnalyticsTool, DocumentTool and explain your choice."),
        ])

    def _setup_graph(self):
        """Connects reasoning and execution nodes in a logical order."""
        self.graph.add_node("MetaReasoning", self.meta_reasoning_node)
        self.graph.add_node("ExecuteTool", self.execute_tool_node)
        self.graph.add_edge(START, "MetaReasoning")
        self.graph.add_edge("MetaReasoning", "ExecuteTool")
        self.graph.add_edge("ExecuteTool", END)

    # -----------------------------
    #   Graph Node Functions
    # -----------------------------

    def meta_reasoning_node(self, state: MetaState) -> MetaState:
        task = state["task_request"]

        # Load chat history safely
        memory_vars = self.memory.load_memory_variables({})
        chat_history = memory_vars.get("chat_history", [])
        if not isinstance(chat_history, list):
            chat_history = []

        print(chat_history)

        # Create PromptValue
        prompt_value = self.meta_reasoning_prompt.format_prompt(
            description=task.description,
            metadata=task.metadata or {},
            chat_history=chat_history,
        )

        # Pass messages directly to the LLM
        output = self.llm.invoke(prompt_value.to_messages())
        text = output.content.strip()

        chosen_tool = next(
            (tool for tool in ["SupportTool", "AnalyticsTool", "DocumentTool"] if tool.lower() in text.lower()),
            "SupportTool",
        )

        state["chosen_tool"] = chosen_tool
        state["reasoning"] = text
        self.memory.save_context({"input": task.description}, {"output": text})

        return state




    def execute_tool_node(self, state: MetaState) -> MetaState:
        """Executes the chosen tool and collects results."""
        try:
            tool = ToolFactory.get_tool_service(state["chosen_tool"])
            result = tool.execute(state["task_request"])
        except Exception as e:
            fallback_msg = f"[Error in {state['chosen_tool']}: {e}]. Falling back to SupportTool."
            tool = ToolFactory.get_tool_service("SupportTool")
            result = tool.execute(state["task_request"]) + "\n" + fallback_msg

        state["output"] = result
        return state

    # -----------------------------
    #   Public Execution Method
    # -----------------------------
    def run(self, task: TaskRequest) -> TaskResult:
        """Run the complete reasoning and execution pipeline."""
        initial_state = MetaState(
            task_request=task,
            chosen_tool="",
            reasoning="",
            output=""
        )

        graph_runner = self.graph.compile()
        final_state = graph_runner.invoke(initial_state)

        return TaskResult(
            task_id=task.task_id,
            chosen_tool=final_state["chosen_tool"],
            reasoning=final_state["reasoning"],
            output=final_state["output"]
        )
