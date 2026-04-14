import json
import os
import s3fs
from llama_parse import LlamaParse
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import qdrant_client
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from dotenv import load_dotenv

load_dotenv()

# 1. Initialize Qdrant Client (persistent)
client = qdrant_client.QdrantClient(url="http://localhost:6333")
collection_name = "finance_docs"

# 2. Setup the Vector Store
vector_store = QdrantVectorStore(
    client=client, 
    collection_name=collection_name
)

# 3. Initialize Semantic Chunking (BGE-Small)
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# 4. Setup Parser with Analyst Prompt
def llama_parse_setup():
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

    return LlamaParse(
        api_key=os.environ.get("LLAMA_CLOUD_API_KEY"),
        result_type="markdown",
        parsing_instruction=FINANCIAL_PARSING_INSTRUCTION, 
        num_workers=4,
        verbose=True
    )

# 5. Connect to MinIO (Local S3)
s3 = s3fs.S3FileSystem(
    key='admin',
    secret='password123',
    endpoint_url='http://localhost:9000'
)

# 6. Ensure bucket exists
bucket_name = "financial-documents"
if not s3.exists(bucket_name):
    s3.mkdir(bucket_name)
    print(f"Created bucket: {bucket_name}")


# 7. Check for existing data
if client.collection_exists(collection_name):
    print(f"✅ Found existing collection '{collection_name}'. Loading from Qdrant...")
    # RE-USE EXISTING DATA
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

else:
    print(f"🚀 Collection not found. Starting Ingestion Pipeline...")
    parser = llama_parse_setup()
    # 1. Load Documents
    file_extractor = {".pdf": parser}
    # reader = SimpleDirectoryReader("data/", file_extractor=file_extractor) - Fbasic S read
    reader = SimpleDirectoryReader(
        input_dir=bucket_name, 
        fs=s3, 
        file_extractor=file_extractor
    )
    documents = reader.load_data()

    # 2. Load Semantic Splitter
    splitter = SemanticSplitterNodeParser(
        buffer_size=5, 
        breakpoint_percentile_threshold=95, 
        embed_model=embed_model
    )

    # 3. Create Nodes
    nodes = splitter.get_nodes_from_documents(documents)
    print(f"✅ Ingestion Complete: Created {len(nodes)} semantic chunks.")

    if nodes:
        print("\n--- SAMPLE CHUNK ---")
        print(nodes[0].get_content()[:500])

    # 5. Create Storage Context
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 6. Convert Nodes into Index and PERSIST
    index = VectorStoreIndex(
        nodes, 
        storage_context=storage_context, 
        embed_model=embed_model
    )

    print("✅ Data successfully embedded and stored in Qdrant!")

# 3. Peek into the Payload
points, _ = client.scroll(
    collection_name=collection_name,
    limit=2,
    with_payload=True
)

print("\n--- 🔍 CLEAN QDRANT INSPECTION ---")
for point in points:
    point=dict(point)
    print(f"🆔 ID: {point['id']}")

    payload = point["payload"]
    for i in payload.keys():
        if i == "_node_content":
            data = json.loads(payload[i])
            for j in data.keys():
                print(j,":",data[j])
            print()
        else:
            print(i,":",payload[i])
    print("-" * 50)