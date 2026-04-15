import os
from dotenv import load_dotenv
from llama_index.llms.groq import Groq
from llama_index.core.query_engine import RetrieverQueryEngine
from retrieval import retriever, test_retrieval 

load_dotenv()

# 1. Setup LLM - Llama 3 70B - financial reasoning
llm = Groq(
    model="llama-3.3-70b-versatile",
    api_key=os.environ.get("GROQ_API_KEY")
)

# 2. Build the Query Engine
query_engine = RetrieverQueryEngine.from_args(
    retriever=retriever, 
    llm=llm
)

# 3. Execution Function
def ask_analyst(question: str):
    print(f"🤔 Analyst is thinking about: {question}...")
    response = query_engine.query(question)
    return response

if __name__ == "__main__":
    user_query = "What is Apple's Net Income in 2025."
    test_retrieval(user_query)
    answer = ask_analyst(user_query)
    
    print("\n" + "="*50)
    print("🤖 ANALYST REPORT:")
    print(answer)
    print("="*50)