import sys
sys.path.append('e:/projects/finsightai/')

from dotenv import load_dotenv
from src.setup import get_embed_model, get_index, get_qdrant_store, get_sparse_model, get_sparse_embedding, test_chunk_retrieval

load_dotenv()

# 1. Setup
client,_,vector_store= get_qdrant_store()
embed_model = get_embed_model()
sparse_model = get_sparse_model()

# 2. Load the Index from the existing Vector Store
index = get_index()

# 3. Hybrid Retriever initialisation
# alpha=0.5 means equal weight to Semantic and Keyword search. 
retriever = index.as_retriever(
    vector_store_query_mode="hybrid", 
    similarity_top_k=10, 
    alpha=0.7
)

if __name__ == "__main__":
    test_chunk_retrieval(retriever,"What is Net Income for Apple in 2025?")