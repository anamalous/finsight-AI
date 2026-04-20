import sys
sys.path.append('e:/projects/finsightai/')

from dotenv import load_dotenv
from llama_index.core.query_engine import RetrieverQueryEngine
from src.setup import get_embed_model, get_index, get_llm, get_qdrant_store, get_sparse_model, test_chunk_retrieval

load_dotenv()

client,_,vector_store = get_qdrant_store()
embed_model = get_embed_model()
sparse_model = get_sparse_model()

# 1. Load the Index from the existing Vector Store
index = get_index()

# 2. Hybrid Retriever initialisation
retriever = index.as_retriever(
    vector_store_query_mode="hybrid", 
    similarity_top_k=10, 
    alpha=0.7
)

# 3. Setup LLM 
llm = get_llm()
# 4. Build the Query Engine
query_engine = RetrieverQueryEngine.from_args(
    retriever=retriever, 
    llm=llm
)

# 5. Execution Function
def ask_analyst(question: str):
    print(f"🤔 Analyst is thinking about: {question}...")
    response = query_engine.query(question)
    return response

if __name__ == "__main__":
    user_query = "What is Apple's Net Income in 2025."
    test_chunk_retrieval(user_query)
    answer = ask_analyst(user_query)
    
    print("\n" + "="*50)
    print("🤖 ANALYST REPORT:")
    print(answer)
    print("="*50)