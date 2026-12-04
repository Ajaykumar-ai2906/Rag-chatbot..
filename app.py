import streamlit as st
import io
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
import google.generativeai as genai

# Page Configuration
st.set_page_config(page_title="AI Incident RAG Copilot", layout="wide")
st.title("🤖 AI Incident RAG Copilot")
st.write("Upload an Incident PDF report and ask questions based on its content.")

# Sidebar Inputs
api_key = st.sidebar.text_input("Enter Google Gemini API Key:", type="password")
uploaded_file = st.sidebar.file_uploader("Upload Incident PDF", type=["pdf"])

# 1. In-memory PDF Loader with Edge Case Safety
def load_pdf_from_bytes(file_bytes):
    try:
        pdf_file = io.BytesIO(file_bytes)
        reader = PdfReader(pdf_file)
        docs = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = text.replace('\x00', '').encode('utf-8', 'ignore').decode('utf-8')
            if text.strip():
                docs.append(Document(page_content=text, metadata={"page": i + 1}))
        return docs
    except Exception as e:
        raise ValueError(f"Could not read PDF: {e}")

# 2. Local HuggingFace Embedding Model Cache
@st.cache_resource
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 3. Vectorstore Processing
def process_pdf(file_bytes):
    docs = load_pdf_from_bytes(file_bytes)
    if not docs:
        raise ValueError("The uploaded PDF file is empty or unreadable text.")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    embeddings = get_embedding_model()
    return InMemoryVectorStore.from_documents(splits, embeddings)

# 4. Dynamic Model Search (Zero 404 Errors System)
def generate_answer_dynamically(prompt):
    # Fetch all models supported by user's specific API key
    try:
        all_models = list(genai.list_models())
        supported_models = []
        for m in all_models:
            if 'generateContent' in m.supported_generation_methods:
                # Remove 'models/' prefix for GenerativeModel call
                clean_name = m.name.replace('models/', '')
                supported_models.append(clean_name)
    except Exception as e:
        supported_models = ['gemini-1.5-flash-latest', 'gemini-1.5-flash', 'gemini-1.5-pro']

    if not supported_models:
        raise RuntimeError("No text generation models found for this API key.")

    # Try supported models one by one
    last_err = None
    for model_name in supported_models:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(prompt)
            return response, model_name
        except Exception as e:
            last_err = e
            continue

    raise last_err

# Main Execution Flow
if not api_key:
    st.info("👈 Please enter your Google Gemini API Key in the sidebar to begin.")
elif not uploaded_file:
    st.info("👈 Please upload an Incident PDF report file to start asking questions.")
else:
    try:
        # Configure API
        genai.configure(api_key=api_key)
        
        # State Management
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        if "vectorstore" not in st.session_state or st.session_state.get("current_file_id") != file_id:
            with st.spinner("Processing PDF document... Please wait."):
                st.session_state.vectorstore = process_pdf(uploaded_file.getvalue())
                st.session_state.current_file_id = file_id
            st.success("PDF Processed Successfully! Ask your question below.")

        vectorstore = st.session_state.vectorstore
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

        user_query = st.text_input("Ask any question about the document:")
        
        if user_query:
            if not user_query.strip():
                st.warning("Please enter a valid question.")
            else:
                with st.spinner("Analyzing document and generating answer..."):
                    docs_found = retriever.invoke(user_query)
                    
                    if not docs_found:
                        st.warning("No relevant information found in the document for your query.")
                    else:
                        context_text = "\n\n".join([f"[Page {doc.metadata.get('page', 'N/A')}]: {doc.page_content}" for doc in docs_found])
                        
                        prompt = f"""You are an expert AI assistant specializing in report analysis.
Answer the user's question accurately based ONLY on the provided context below. 
If the answer is not mentioned in the context, explicitly state "I cannot find the answer in the provided document."

Context:
{context_text}

Question: {user_query}

Answer:"""
                        
                        # Generate answer via dynamic active model
                        response, used_model = generate_answer_dynamically(prompt)
                        
                        if response and hasattr(response, 'text') and response.text:
                            st.markdown(f"### 💡 Answer (via `{used_model}`):")
                            st.write(response.text)
                            
                            with st.expander("🔍 View Referenced Context Chunks"):
                                for doc in docs_found:
                                    st.write(f"**Page {doc.metadata.get('page', 'N/A')}**")
                                    st.write(doc.page_content)
                                    st.divider()
                        else:
                            st.error("Received an empty response from model.")
                            
    except Exception as e:
        err_msg = str(e)
        if "429" in err_msg:
            st.error("⚠️ **API Quota Exceeded (429):** Your Gemini API Key has hit its rate limit. Please wait 1 minute or generate a new free key at [Google AI Studio](https://aistudio.google.com/app/apikey).")
        else:
            st.error(f"An error occurred: {e}")
