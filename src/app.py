import sys
from setup import get_minio_connection
sys.path.append('e:/projects/finsightai/')

from dotenv import load_dotenv
import streamlit as st
from src.agent import get_agent

load_dotenv()

# 1. MinIO Client Setup
s3, bucket_name = get_minio_connection()

# 2. Sidebar Upload Function
with st.sidebar:
    st.header("📤 Document Ingestion")
    uploaded_file = st.file_uploader("Upload new 10-K (PDF)", type="pdf")
    
    if uploaded_file is not None:
        if st.button("🚀 Process & Index"):
            with st.spinner(f"Ingesting {uploaded_file.name}..."):
                file_path = "financial-documents/"+uploaded_file.name
                with s3.open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
        
                print(f"Uploaded {uploaded_file.name} to {file_path}")

                from src.ingestion import ingest_file
                success = ingest_file(file_path=file_path)
            
                if success:
                    st.success(f"Successfully indexed {uploaded_file.name}!")
                    st.rerun() # refresh agent session
    st.divider()
    
    # 📚 The Knowledge Base Section
    st.header("📚 Knowledge Base")
    try:
        s3, bucket_name = get_minio_connection()
        # s3.ls returns a list of 'bucket_name/filename'
        files = s3.ls(bucket_name)
        
        if not files:
            st.info("No documents indexed yet.")
        else:
            for file_path in files:
                display_name = file_path.split('/')[-1]
                st.write(f"📄 {display_name}")
                
    except Exception as e:
        st.error("Could not sync with MinIO.")

# 3. Page Configuration
st.set_page_config(page_title="FinsightAI | Financial Analyst", layout="wide")

st.title("📈 FinsightAI: 2025 Financial Intelligence")
st.markdown("---")

# 4. Sidebar for Controls & Ops
with st.sidebar:
    st.header("🛠️ Analyst Controls")
    if st.button("🔍 Open Phoenix Traces"):
        st.link_button("Go to Phoenix Dashboard", "http://localhost:6006")
    
    st.divider()
    st.info("Agent Status: **Online** (Llama 3.1 via Groq)")
    st.info("Memory: **Semantic Cache Active**")

# 5. Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 6. Chat Input & Agent Logic
if prompt := st.chat_input("Ask about NVIDIA's 2025 Net Income..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.status(f"🤔 Pondering: {prompt}", expanded=True) as status:
            st.write("🔍 Searching financial documents in Qdrant...")
        
            # Call your agent
            agent = get_agent()
            response = agent.chat(prompt)

            st.write("📊 Analyzing data with Llama 3.1...")
        
            # Update the status once finished
            status.update(label="✅ Analysis Complete!", state="complete", expanded=False)

        full_response = str(response)
        st.markdown(full_response)
        
        # Add assistant response to history
        st.session_state.messages.append({"role": "assistant", "content": full_response})

    # 7. Show Sources in an Expander
    if hasattr(response, 'source_nodes'):
        with st.expander("📚 View Sources (Retrieved Data)"):
            for node in response.source_nodes:
                st.write(f"**Source:** {node.metadata.get('file_name', 'Unknown')}")
                st.caption(node.get_content()[:300] + "...")
                st.divider()