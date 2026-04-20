import os
from dotenv import load_dotenv
from llama_index.llms.groq import Groq
from fastembed import SparseTextEmbedding
from llama_index.core import VectorStoreIndex
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_parse import LlamaParse
from redisvl.extensions.llmcache import SemanticCache
import qdrant_client
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import s3fs
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

exporter = OTLPSpanExporter(endpoint="http://localhost:6006/v1/traces") # collector is listening
provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(exporter))
trace.set_tracer_provider(provider)

LlamaIndexInstrumentor().instrument()
print("🔭 Observability Bridge Active: Sending traces to http://localhost:6006")

load_dotenv()
_client,_collection_name,_vector_store = None, None, None

def get_qdrant_store():
    global _client, _collection_name,_vector_store
    if not _client:
        _client = qdrant_client.QdrantClient(url="http://localhost:6333")
    if not _collection_name:    
        _collection_name = "finance_docs"
    if not _vector_store:
        _vector_store = QdrantVectorStore(
            client=_client, 
            collection_name=_collection_name,
            enable_hybrid=True,
            batch_size=64,
            sparse_doc_fn=get_sparse_embedding,
            sparse_query_fn=get_sparse_embedding
        )
    return _client,_collection_name,_vector_store

_embed_model = None
def get_embed_model():
    global _embed_model
    if not _embed_model:
        _embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return _embed_model

_parser = None
def get_llama_parse():
    FINANCIAL_PARSING_INSTRUCTION = """
    The provided document is a highly structured financial report (10-K, 10-Q, or Earnings Transcript).
    Your goal is to extract content for a financial analyst copilot. 

    1. TABLES: Extract all financial tables (Balance Sheets, Income Statements, Cash Flow) 
    with perfect structural integrity in Markdown format.
    2. DISCARD: Remove all legal disclaimers, forward-looking statement warnings, 
    page numbers, and repetitive headers/footers.
    3. STRUCTURE: Use Markdown headers (#, ##, ###) to maintain the document's 
    original section hierarchy (e.g., "Item 1. Business", "Risk Factors").
    4. CLEANING: Ignore 'Welcome' messages or introductory boilerplate from transcripts.
    5. NUMBERS: Ensure all numerical data and currency symbols are preserved exactly as written.
    """

    global _parser
    if not _parser:
        _parser = LlamaParse(
            api_key=os.environ.get("LLAMA_CLOUD_API_KEY"),
            result_type="markdown",
            parsing_instruction=FINANCIAL_PARSING_INSTRUCTION, 
            num_workers=4,
            verbose=True
        )
    return _parser

_s3, _bucket_name = None, None
def get_minio_connection():
    global _s3, _bucket_name
    if not _s3:
        _s3 = s3fs.S3FileSystem( # add supabase - connect option as well
            key='admin',
            secret='password123',
            endpoint_url='http://localhost:9000'
        )

    if not _bucket_name:
        _bucket_name = "financial-documents"
    if not _s3.exists(_bucket_name):
        _s3.mkdir(_bucket_name)
        print(f"Created bucket: {_bucket_name}")
    
    return _s3, _bucket_name

_sparse_model = None
def get_sparse_model():
    global _sparse_model
    if not _sparse_model:
        _sparse_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")
    return _sparse_model

def get_sparse_embedding(texts): # texts - batch of chunks under process
    embeddings = list(get_sparse_model().embed(texts))
    indices = [emb.indices for emb in embeddings]
    values = [emb.values for emb in embeddings]
    return indices, values

_index = None
def get_index():
    global _index
    if not _index:
        _index = VectorStoreIndex.from_vector_store(get_qdrant_store()[2], embed_model=get_embed_model())
    return _index
    
def test_chunk_retrieval(retriever,query):
    print(f"\n🔍 Querying: {query}")
    nodes = retriever.retrieve(query)
    for i, node in enumerate(nodes):
        print(f"\n--- Result {i+1} (Score: {node.score:.4f}) ---")
        print(f"Source: {node.metadata.get('file_name')}")
        print(f"Content: {node.text[:600]}...")
        print("-" * 30)

_llm = None
def get_llm():
    global _llm
    if not _llm:
        _llm = Groq(
            # model="llama-3.3-70b-versatile",
            model="llama-3.1-8b-instant",
            api_key=os.environ.get("GROQ_API_KEY")
        )
    return _llm

def parse_document(file_path):
    s3, bucket_name = get_minio_connection()
    file_extractor = {".pdf": get_llama_parse()}
    # reader = SimpleDirectoryReader("data/", file_extractor=file_extractor) - basic FS read
    reader = SimpleDirectoryReader(
        input_files = [file_path],
        fs=s3, 
        file_extractor=file_extractor
    )
    return reader.load_data()

_llm_cache = None
def get_llm_cache():
    global _llm_cache
    if _llm_cache is None:
        _llm_cache = SemanticCache(
            name="finsight_cache",
            redis_url="redis://localhost:6379",
            distance_threshold=0.01
        )
    return _llm_cache

def cached_llm_call(prompt):
    check = get_llm_cache().check(prompt=prompt)
    if check:
        return check[0]["response"]
    return None
    
def cache_response(prompt,response):
    get_llm_cache().store(prompt=prompt, response=response)
    

