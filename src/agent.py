from llama_index.core import Settings
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.query_engine import SubQuestionQueryEngine
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
from query import llm
from retrieval import index

Settings.llm = llm

aapl_2025 = index.as_query_engine(
    similarity_top_k=5,
    filters=MetadataFilters(filters=[ExactMatchFilter(key="file_name", value="aapl_10-k.pdf")]),
    vector_store_query_mode="hybrid",
    alpha=0.5 
)

netflix_2025 = index.as_query_engine(
    similarity_top_k=5,
    filters=MetadataFilters(filters=[ExactMatchFilter(key="file_name", value="netf_2025_10k.pdf")]),
    vector_store_query_mode="hybrid",
    alpha=0.5 
)

tool_aapl = QueryEngineTool(
    query_engine=aapl_2025,
    metadata=ToolMetadata(
        name="aapl_2025_10k",
        description="Provides financial data for Apple's 2025."
    )
)

tool_netf = QueryEngineTool(
    query_engine=netflix_2025,
    metadata=ToolMetadata(
        name="netf_2025_10k",
        description="Provides financial data for Netflix's 2025."
    )
)

s_engine = SubQuestionQueryEngine.from_defaults(
    query_engine_tools=[tool_aapl, tool_netf],
    llm=llm,
    use_async=False # necessary to wait for each response before compiling
)

response = s_engine.query("How do Current Assets compare for Apple and Netflix in 2025?")
print(response.response)
