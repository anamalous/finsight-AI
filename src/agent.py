import sys
sys.path.append('e:/projects/finsightai/')

from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.core.query_engine import SubQuestionQueryEngine
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from src.cachedengine import CachedSubQuestionQueryEngine
from src.setup import cache_response, cached_llm_call, get_llm
from src.tool_registry import get_tool_retriever
from src.intelligence import roi_tool, de_tool, stock_tool
from llama_index.core.memory import ChatMemoryBuffer

load_dotenv()

Settings.llm = get_llm()

# query = "Find Apple's Total Liabilities and Total Shareholders' Equity for 2025 from the reports, and then calculate the Debt-to-Equity ratio"
# query = """Hey capitalContext, compare the profitability and performance of Apple 
# and NVIDIA in 2025. Which of them was using investing their money better?."""
query = "Compare the assets of Apple and NVIDIA for 2025."

SYSTEM_PROMPT = """
You are 'capitalContext AI co-pilot', a senior financial analyst. 
Your goal is to provide precise, data-driven insights using the tools provided.
1. When asked for comparisons, use tables where possible.
2. Always cite the specific report (e.g., AAPL 2025) when providing data.
3. If a calculation is required, show your work (the raw numbers used).
4. If data is missing, do not hallucinate; state clearly what is missing.
5. Convert 'million' or (in millions) annotated values (in tables or column headers) to their appropriate mathematical equivalent ie. for million multiply value with 1000000 for absolute value.
6. Prioritise finding values tagged with the specific metric in search (eg: match Net Income over just matching the term 'Income' in the retrieved data).
7. If a particular value required for inference, calculation or comparison cannot be found then don not retry more than once. Skip that calculation / comparison / action and go to the next requirement.
8. For each value or information you extract from the retrieved content, YOU HAVE TO PROVIDE A CITATION from the PDF / file / page it came from (like 'Source: PDF - X, Page - n').
"""

_cache_engine = None
def get_cache_engine():
    global _cache_engine
    if not _cache_engine:
        # retriever query engine expects a document retriever 
        # we want to retrieve tools not text chunks
        # router query engine tries to pick ONE best tool
        tool_retriever = get_tool_retriever(top_k=2)
        choices = tool_retriever.retrieve(query)
        print("CHOICES:",len(choices))
        s_engine = SubQuestionQueryEngine.from_defaults(
            query_engine_tools=choices,
            llm=get_llm(),
            use_async=False # wait for each response
        )
        _cache_engine = CachedSubQuestionQueryEngine(sub_question_engine=s_engine) # internal query cache support
    return _cache_engine

_pdf_tool = None
def get_pdf_tool():
    global _pdf_tool
    if not _pdf_tool:
        _pdf_tool = QueryEngineTool(
            # query_engine=s_engine,
            query_engine=get_cache_engine(),
            metadata=ToolMetadata(
                name="financial_report_search",
                description="""Search through 10-K reports for specific numbers like Net Income, Assets, or Liabilities.
                    Search for specific financial figures (Revenue, Net Income) for a SINGLE company at a time.
                    Do NOT ask this tool to compare; Use it to fetch the data for each company separately."""
                )
            )
    return _pdf_tool

_all_tools = None
def get_all_tools():
    global _all_tools
    if not _all_tools: 
        _all_tools = [get_pdf_tool(), roi_tool, de_tool, stock_tool] 
    return _all_tools

_agent = None
def get_agent():
    global _agent
    if not _agent:
        memory = ChatMemoryBuffer.from_defaults(token_limit=1500)
        _agent = ReActAgent.from_tools(
            tools=get_all_tools(),llm=get_llm(),
            system_prompt=SYSTEM_PROMPT, 
            memory=memory,verbose=True,
            use_async=False,max_iterations=30,
        )
    return _agent

if __name__ == "__main__":
    cached_answer = cached_llm_call(query)

    if cached_answer:
        print("🚀 Serving from Semantic Cache...")
        response_text = cached_answer
    else:
        response = get_agent().chat(query)
        response_text = response.response
        cache_response(query, response_text)
    print(response_text)