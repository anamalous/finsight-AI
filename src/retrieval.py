from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from fastembed import SparseTextEmbedding
import qdrant_client

load_dotenv()

# 1. Setup
client = qdrant_client.QdrantClient(url="http://localhost:6333")
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
sparse_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")

def get_sparse_embedding(texts): # texts - batch of chunks under process
    embeddings = list(sparse_model.embed(texts))
    indices = [emb.indices for emb in embeddings]
    values = [emb.values for emb in embeddings]
    return indices, values

vector_store = QdrantVectorStore(
    client=client, 
    collection_name="finance_docs",
    enable_hybrid=True,
    sparse_doc_fn=get_sparse_embedding,
    sparse_query_fn=get_sparse_embedding
)

# 2. Load the Index from the existing Vector Store
index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

# 3. Hybrid Retriever initialisation
# alpha=0.5 means equal weight to Semantic and Keyword search. 
retriever = index.as_retriever(
    vector_store_query_mode="hybrid", 
    similarity_top_k=10, 
    alpha=0.7
)

def test_retrieval(query):
    print(f"\n🔍 Querying: {query}")
    nodes = retriever.retrieve(query)
    for i, node in enumerate(nodes):
        print(f"\n--- Result {i+1} (Score: {node.score:.4f}) ---")
        print(f"Source: {node.metadata.get('file_name')}")
        print(f"Content: {node.text[:600]}...")
        print("-" * 30)

if __name__ == "__main__":
    test_retrieval("What is Net Income for Apple in 2025?")