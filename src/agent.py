from llama_index.core import Settings
from llama_index.core.query_engine import RetrieverQueryEngine
from query import llm
from setup import get_llm
from tool_registry import get_tool_retriever

Settings.llm = llm

tool_retriever = get_tool_retriever(top_k=2)

# fix key error
s_engine = RetrieverQueryEngine.from_args(
    retriever=tool_retriever,
    llm=get_llm()
)
response = s_engine.query("How do Current Assets compare for Apple and Netflix in 2025?")
print(response.response)
