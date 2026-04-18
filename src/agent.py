from llama_index.core import Settings
from llama_index.core.query_engine import SubQuestionQueryEngine
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from setup import get_llm
from tool_registry import get_tool_retriever
from intelligence import roi_tool, de_tool, stock_tool
from llama_index.core.memory import ChatMemoryBuffer

Settings.llm = get_llm()

# query = "Find Apple's Total Liabilities and Total Shareholders' Equity for 2025 from the reports, and then calculate the Debt-to-Equity ratio"
query = """Hey capitalContext, compare the profitability and performance of Apple 
and NVIDIA in 2025. Which of them was using investing their money better?."""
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
        description="""Search through 10-K reports for specific numbers like Net Income, Assets, or Liabilities.
                    Search for specific financial figures (Revenue, Net Income) for a SINGLE company at a time.
                    Do NOT ask this tool to compare; Use it to fetch the data for each company separately."""
        )
)
all_tools = [pdf_tool, roi_tool, de_tool, stock_tool] 
memory = ChatMemoryBuffer.from_defaults(token_limit=1500)

SYSTEM_PROMPT = """
You are 'capitalContext AI co-pilot', a senior financial analyst. 
Your goal is to provide precise, data-driven insights using the tools provided.
1. When asked for comparisons, use tables where possible.
2. Always cite the specific report (e.g., AAPL 2025) when providing data.
3. If a calculation is required, show your work (the raw numbers used).
4. If data is missing, do not hallucinate; state clearly what is missing.
5. Convert 'million' annotated values to their appropriate mathematical equivalent.
6. Prioritise finding values tagged with the specific metric in search (eg: match Net Income over just matching the term 'Income' in the retrieved data).
7. If a particular value required for inference, calculation or comparison cannot be found then don not retry more than once. Skip that calculation / comparison / action and go to the next requirement.
"""

# Agent now has a 'brain' (LLM) and 'hands' (Tools)
agent = ReActAgent.from_tools(
    tools=all_tools, 
    llm=get_llm(),
    system_prompt=SYSTEM_PROMPT, 
    memory=memory,
    verbose=True,
    use_async=False,
    max_iterations=30,
)

response = agent.chat(query)
print(response)