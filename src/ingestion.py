import sys
sys.path.append('e:/projects/finsightai/')

import json
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter, VectorStoreQuery
from dotenv import load_dotenv
from src.setup import get_embed_model, get_llm, get_minio_connection, get_qdrant_store, parse_document
from src.tool_registry import extract_metadata_from_nodes, register_new_tool

load_dotenv()

client, collection_name, vector_store = get_qdrant_store()
embed_model = get_embed_model()

def is_file_indexed(file_name):
    if not client.collection_exists(collection_name):
        return False
        
    try:
        results = vector_store.query(
            VectorStoreQuery(
                query_embedding=[0.0] * 384,  # dummy empty query
                # matches only based on file name
                filters=MetadataFilters(filters=[ExactMatchFilter(key="file_name", value=file_name)]),
                similarity_top_k=1
            )
        )
        return len(results.nodes) > 0
    except Exception:
        return False

s3, bucket_name = get_minio_connection()
files_in_minio = s3.ls(bucket_name)

def ingest_file(file_path):
    # 1. Only process if not indexed
    file_name = file_path.split('/')[-1]
    if not is_file_indexed(file_name):
        print(f"🆕 New file detected: {file_name}. Starting parsing...")
        documents = parse_document(file_path)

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

        # 4. Create Storage Context
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        # 5. Convert Nodes into Index and PERSIST
        index = VectorStoreIndex(
            nodes, 
            storage_context=storage_context, 
            embed_model=embed_model
        )
        print("✅ File successfully embedded and stored in Qdrant!")

        # 6. Get ticker and year from first 2 pages
        nodes = Settings.node_parser.get_nodes_from_documents(documents)
        identity = extract_metadata_from_nodes(nodes, get_llm())
        print(f"✅ Identified: {identity.ticker} ({identity.year})")

        # 7. Register new tool in object index
        tools = register_new_tool(file_name, identity.ticker, identity.year)

    else:
        print(f"⏭️ {file_name} already indexed. Skipping.")

for file_path in files_in_minio:
    ingest_file(file_path)

if __name__ == "__main__":
    # Peek into the Payload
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

