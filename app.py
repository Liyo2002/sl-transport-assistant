import streamlit as st
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from utils.rag_pipeline import build_or_load_vectorstore

# Page Setup
st.set_page_config(page_title="Sri Lanka Transport Assistant", page_icon="🚌", layout="wide")
st.title("🚌 Sri Lanka Transport Assistant")
st.caption("Multi-Agent RAG System for Sri Lanka Bus & Train Transport")

# Load API Keys from Streamlit secrets
groq_key = st.secrets.get("GROQ_API_KEY")
openrouter_key = st.secrets.get("OPENROUTER_API_KEY")

if not groq_key or not openrouter_key:
    st.error("Please configure GROQ_API_KEY and OPENROUTER_API_KEY in .streamlit/secrets.toml")
    st.stop()

# Initialize LLM Agents
router_llm = ChatGroq(groq_api_key=groq_key, model_name="llama-3.1-8b-instant")
planner_llm = ChatGroq(groq_api_key=groq_key, model_name="llama-3.3-70b-versatile")
critic_llm = ChatGroq(groq_api_key=groq_key, model_name="llama-3.3-70b-versatile")
# Load Vectorstore Index
@st.cache_resource
def load_rag():
    return build_or_load_vectorstore()

with st.spinner("Initializing Vector Knowledge Base..."):
    vectorstore = load_rag()

# Chat History Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Query Processing
if prompt := st.chat_input("Ask about bus routes, train schedules, fares, or expressway rules..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_box = st.status("Thinking & Searching Knowledge Base...", expanded=True)
        
        # 1. Router Agent Decision
        status_box.write("🔄 **Router Agent:** Classifying query intent...")
        router_prompt = f"Categorize this transport query: '{prompt}'. Reply briefly."
        route_decision = router_llm.invoke(router_prompt).content
        
        # 2. Retriever Search
        status_box.write("📚 **Retriever:** Searching `data/corpus` vector index...")
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke(prompt)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # 3. Planner Agent Draft
        status_box.write("✍️ **Planner Agent:** Synthesizing context and drafting response...")
        planner_prompt = f"""You are a helpful Sri Lanka transport assistant. 
Context from transport docs:
{context}

User Query: {prompt}

Draft a clear, precise answer using only the context provided."""
        draft = planner_llm.invoke(planner_prompt).content
        
        # 4. Critic Agent Refinement
        status_box.write("🔍 **Critic Agent:** Reviewing accuracy and refining final output...")
        critic_prompt = f"""Review and polish this answer for the user query.
User Query: {prompt}
Draft Answer: {draft}

Ensure it is polite, highly accurate, and well-structured."""
        final_ans = critic_llm.invoke(critic_prompt).content
        
        status_box.update(label="Response Generated!", state="complete", expanded=False)
        
        st.markdown(final_ans)
        st.session_state.messages.append({"role": "assistant", "content": final_ans})