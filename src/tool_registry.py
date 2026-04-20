import os
import sys
sys.path.append('e:/projects/finsightai/')

import json
from llama_index.core.objects import ObjectIndex, SimpleToolNodeMapping
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from src.schema import FileIdentity
from src.setup import get_embed_model, get_index, get_minio_connection, get_llm, parse_document

embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
llm = get_llm()
Settings.embed_model = get_embed_model()
Settings.llm = llm

s3, bucket_name = get_minio_connection()
files_in_minio = s3.ls(bucket_name)
tools=[]

def extract_metadata_from_nodes(nodes, llm):
    structured_llm = llm.as_structured_llm(FileIdentity) 
    cover_page_text = "\n".join([n.get_content() for n in nodes[:2]])
    
    prompt = f"Analyze this report cover page and extract the ticker, year, and company:\n{cover_page_text}"
    
    prediction = structured_llm.complete(prompt)
    return prediction.raw

def create_tool_for_file(file_name, ticker, year):
    engine = get_index().as_query_engine(
        filters=MetadataFilters(filters=[
            ExactMatchFilter(key="file_name", value=file_name)
        ]),
    )
    
    return QueryEngineTool(
        query_engine=engine,
        metadata=ToolMetadata(
            name=f"{ticker}_{year}_report",
            description=f"{ticker}: Financial data for {ticker} for {year}."
        ),
    )

def build_tool_index(tools, persist_dir="./tool_storage"):
    tool_mapping = SimpleToolNodeMapping.from_objects(tools)
    
    obj_index = ObjectIndex.from_objects(
        tools,
        tool_mapping,
        index_cls=VectorStoreIndex,
    )
    
    obj_index.persist(persist_dir=persist_dir)
    return obj_index

def update_manifest(tool_name, file_name, ticker, year, persist_dir):
    manifest_path = os.path.join(persist_dir, "registry_manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
    
    manifest[tool_name] = {
        "file_name": file_name,
        "ticker": ticker,
        "year": year
    }
    
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=4)

def register_new_tool(file_name, ticker, year, persist_dir="./tool_storage"):
    new_tool = create_tool_for_file(file_name, ticker, year)
    
    if os.path.exists(persist_dir):
        tool_mapping = SimpleToolNodeMapping.from_objects([new_tool]) 
        obj_index = ObjectIndex.from_persist_dir(
            persist_dir=persist_dir, 
            object_node_mapping=tool_mapping
        )
        
        obj_index.insert_object(new_tool)
    else:
        obj_index = build_tool_index([new_tool], persist_dir=persist_dir)
    update_manifest(new_tool.metadata.name, file_name, ticker, year, persist_dir)
    
    obj_index.persist(persist_dir=persist_dir)
    return obj_index

def get_tool_retriever(top_k=3, persist_dir="./tool_storage"):
    # Loads index and returns retriever that finds best tools for a query
    if not os.path.exists(persist_dir):
        raise FileNotFoundError("No tool registry found. Please run ingestion first.")
    
    manifest_path = os.path.join(persist_dir, "registry_manifest.json")
    rehydrated_tools = []
    
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
            
        for tool_name, info in manifest.items():
            print(f"🔄 Rehydrating: {tool_name}")
            rehydrated_tools.append(
                create_tool_for_file(info['file_name'], info['ticker'], info['year']))

    tool_mapping = SimpleToolNodeMapping.from_objects(rehydrated_tools) # bring tools back in memory
    
    obj_index = ObjectIndex.from_persist_dir(
        persist_dir=persist_dir, 
        object_node_mapping=tool_mapping
    )
    
    return obj_index.as_retriever(similarity_top_k=top_k)

if __name__ == "__main__":
    for file_path in files_in_minio:
        documents = parse_document(file_path)
        nodes = Settings.node_parser.get_nodes_from_documents(documents)

        identity = extract_metadata_from_nodes(nodes, llm)
        print(f"✅ Identified: {identity.ticker} ({identity.year})")

        file_name = file_path.split('/')[-1]
        obj_index = register_new_tool(file_name, identity.ticker, identity.year)


    tool_mapping = SimpleToolNodeMapping.from_objects([]) 
    obj_index = obj_index = ObjectIndex.from_persist_dir(
        persist_dir="./tool_storage", 
        object_node_mapping=tool_mapping
    )
    internal_index = obj_index._index 
    all_nodes = internal_index.docstore.docs.values()

    print(f"--- Tool Registry Contents ({len(all_nodes)} tools) ---")
    for node in all_nodes:
        print(f"Tool Name: {node.metadata['name']}")
        print(f"Description: {node.get_content()}")
        print("-" * 30)