from llama_index.core import Settings
from llama_index.core.query_engine import SubQuestionQueryEngine
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from setup import get_llm
from tool_registry import get_tool_retriever
from intelligence import roi_tool, de_tool, stock_tool

Settings.llm = get_llm()

query = "Find Apple's Net Income and Total Shareholders' Equity for 2025 from the reports, and then calculate the Debt-to-Equity ratio"
tool_retriever = get_tool_retriever(top_k=2)
choices = tool_retriever.retrieve(query)
print("CHOICES:",len(choices))

# retriever query engine expects a document retriever 
# we want to retrieve tools not text chunks
# router query engine tries to pick ONE best tool
s_engine = SubQuestionQueryEngine.from_defaults(
    query_engine_tools=choices,
    llm=get_llm(),
    use_async=False # wait for each response
)

# response = s_engine.query(query)
# print(response.response)

pdf_tool = QueryEngineTool(
    query_engine=s_engine,
    metadata=ToolMetadata(
        name="financial_report_search",
        description="Search through 10-K reports for specific numbers like Net Income, Assets, or Liabilities."
    )
)
all_tools = [pdf_tool, roi_tool, de_tool, stock_tool] 

# Agent now has a 'brain' (LLM) and 'hands' (Tools)
agent = ReActAgent.from_tools(
    tools=all_tools, 
    llm=get_llm(), 
    verbose=True
)

response = agent.chat(query)
print(response)