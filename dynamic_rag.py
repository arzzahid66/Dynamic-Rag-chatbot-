import streamlit as st
import json
from pinecone import Pinecone, ServerlessSpec
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

import time

# Page configuration
st.set_page_config(page_title="Local Food RAG Assistant", page_icon="🌱", layout="wide")

# Initialize session state
if 'page' not in st.session_state:
    st.session_state.page = 'setup'
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'index_created' not in st.session_state:
    st.session_state.index_created = False
if 'config' not in st.session_state:
    st.session_state.config = {}

# Helper Functions
def create_embeddings(api_key):
    """Create Google embeddings instance"""
    return GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=api_key,
        task_type="retrieval_document",
        dimensions=768
    )

def initialize_pinecone(api_key, index_name):
    """Initialize Pinecone and create/connect to index"""
    pc = Pinecone(api_key=api_key)
    
    # Check if index exists, delete it to create fresh index with new data
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    
    if index_name in existing_indexes:
        pc.delete_index(index_name)
        time.sleep(1)  # Wait for index to be deleted
    
    # Create new index
    pc.create_index(
        name=index_name,
        dimension=768,
        metric='cosine',
        spec=ServerlessSpec(cloud='aws', region='us-east-1')
    )
    time.sleep(1)  # Wait for index to be ready
    
    return pc.Index(index_name)

def chunk_text(text, chunk_size=500, chunk_overlap=50):
    """Split text into chunks"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    return splitter.split_text(text)

def ingest_data_to_pinecone(text_data, embeddings, index):
    """Ingest text data into Pinecone"""
    chunks = chunk_text(text_data)
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    vectors = []
    for i, chunk in enumerate(chunks):
        # Create embedding
        embedding = embeddings.embed_query(chunk)
        
        # Prepare vector
        vectors.append({
            'id': f'chunk_{i}',
            'values': embedding,
            'metadata': {'text': chunk}
        })
        
        # Update progress
        progress = (i + 1) / len(chunks)
        progress_bar.progress(progress)
        status_text.text(f'Processing chunk {i+1}/{len(chunks)}')
    
    # Upsert to Pinecone
    index.upsert(vectors=vectors)
    progress_bar.empty()
    status_text.empty()
    
    return len(chunks)

def query_pinecone(query, embeddings, index, top_k=5):
    """Query Pinecone for relevant context"""
    query_embedding = embeddings.embed_query(query)
    
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )
    
    # Extract and combine context
    context = "\n\n".join([match['metadata']['text'] for match in results['matches']])
    return context

def generate_response(user_input, context, llm, system_prompt):
    """Generate response using LLM"""
    prompt_template = ChatPromptTemplate.from_template(system_prompt)
    chain = prompt_template | llm
    
    response = chain.invoke({
        "user_input": user_input,
        "context": context
    })
    
    return response.content

# SETUP PAGE
if st.session_state.page == 'setup':
    st.title("🌱 Local Food RAG Assistant - Setup")
    st.markdown("### Configure your assistant with API keys and data")
    
    with st.form("setup_form"):
        st.subheader("1️⃣ API Configuration")
        
        col1, col2 = st.columns(2)
        with col1:
            gemini_api_key = st.text_input(
                "Gemini API Key",
                type="password",
                help="Get your API key from Google AI Studio"
            )
        
        with col2:
            pinecone_api_key = st.text_input(
                "Pinecone API Key",
                type="password",
                help="Get your API key from Pinecone dashboard"
            )
        
        index_name = st.text_input(
            "Pinecone Index Name",
            value="local-food-rag",
            help="Name for your Pinecone index"
        )
        
        st.subheader("2️⃣ System Prompt")
        system_prompt = st.text_area(
            "System Prompt",
            value="""You are an expert personal knowledge base assistant for a local food delivery service. 
Always provide answers based on the given context. Be friendly, warm, and community-focused.

User Question: {user_input}

Context from Knowledge Base:
{context}

Generate a helpful and accurate response based on the context above.""",
            height=200,
            help="This guides how the AI responds to queries"
        )
        
        st.subheader("3️⃣ Few-Shot Examples (Optional)")
        few_shot_examples = st.text_area(
            "Example Q&A Pairs",
            value="""Example 1:
Q: What does local-to-local mean?
A: Local-to-local refers to sourcing and distributing food products directly from local farmers to nearby consumers, minimizing transportation and ensuring fresher produce.

Example 2:
Q: Why are prices higher than supermarkets?
A: Our prices support fair wages and sustainable farming practices. You're getting superior quality, fresher products, and directly supporting small local farmers.""",
            height=150,
            help="Provide example questions and ideal answers"
        )
        
        st.subheader("4️⃣ Upload Your Data")
        uploaded_file = st.file_uploader(
            "Upload text file (.txt or .json)",
            type=['txt', 'json'],
            help="Upload the knowledge base document"
        )
        
        submit_button = st.form_submit_button("🚀 Initialize RAG System", use_container_width=True)
        
        if submit_button:
            if not gemini_api_key or not pinecone_api_key:
                st.error("❌ Please provide both API keys!")
            elif not uploaded_file:
                st.error("❌ Please upload a data file!")
            else:
                try:
                    with st.spinner("🔧 Setting up your RAG system..."):
                        # Read uploaded file
                        if uploaded_file.name.endswith('.json'):
                            text_data = uploaded_file.read().decode('utf-8')
                        else:
                            text_data = uploaded_file.read().decode('utf-8')
                        
                        # Initialize components
                        st.info("📊 Creating embeddings model...")
                        embeddings = create_embeddings(gemini_api_key)
                        
                        st.info("🔗 Connecting to Pinecone...")
                        index = initialize_pinecone(pinecone_api_key, index_name)
                        
                        st.info("📥 Ingesting data into Pinecone...")
                        num_chunks = ingest_data_to_pinecone(text_data, embeddings, index)
                        
                        # Store configuration
                        st.session_state.config = {
                            'gemini_api_key': gemini_api_key,
                            'pinecone_api_key': pinecone_api_key,
                            'index_name': index_name,
                            'system_prompt': system_prompt,
                            'few_shot_examples': few_shot_examples,
                            'embeddings': embeddings,
                            'index': index
                        }
                        
                        st.session_state.index_created = True
                        
                        st.success(f"✅ Successfully ingested {num_chunks} chunks into Pinecone!")
                        st.balloons()
                        time.sleep(1)
                        st.session_state.page = 'chat'
                        st.rerun()
                        
                except Exception as e:
                    st.error(f"❌ Error during setup: {str(e)}")

# CHAT PAGE
elif st.session_state.page == 'chat':
    st.title("🌱 Local Food Assistant - Chat")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        st.success("✅ System Ready")
        st.info(f"📇 Index: {st.session_state.config['index_name']}")
        
        if st.button("🔄 Reconfigure System"):
            st.session_state.page = 'setup'
            st.session_state.messages = []
            st.rerun()
        
        st.markdown("---")
        st.markdown("### 💡 Example Questions")
        st.markdown(st.session_state.config['few_shot_examples'])
        
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask me anything about local food delivery..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                try:
                    # Query Pinecone for context
                    context = query_pinecone(
                        prompt,
                        st.session_state.config['embeddings'],
                        st.session_state.config['index']
                    )
                    
                    # Initialize LLM
                    llm = ChatGoogleGenerativeAI(
                        model="gemini-2.5-flash",
                        temperature=0,
                        api_key=st.session_state.config['gemini_api_key']
                    )
                    
                    # Generate response
                    response = generate_response(
                        prompt,
                        context,
                        llm,
                        st.session_state.config['system_prompt']
                    )
                    
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    error_msg = f"❌ Error generating response: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})