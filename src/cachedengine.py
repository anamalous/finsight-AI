import sys
sys.path.append('e:/projects/finsightai/')

from llama_index.core.query_engine import CustomQueryEngine, BaseQueryEngine
from llama_index.core.base.response.schema import Response
from src.setup import cached_llm_call, cache_response

class CachedSubQuestionQueryEngine(CustomQueryEngine):
    """A wrapper that adds Semantic Caching to the SubQuestion engine."""
    sub_question_engine: BaseQueryEngine

    def custom_query(self, query_str: str):
        cached_res = cached_llm_call(query_str)
        if cached_res:
            return Response(response=cached_res)
        response = self.sub_question_engine.query(query_str)
        cache_response(query_str, response.response)
        
        return response