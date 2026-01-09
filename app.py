import api_keys

import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader

#important for RAG
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

import time

llm = ChatGroq(model="llama-3.1-8b-instant")

prompt = ChatPromptTemplate.from_template(
"""
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question.
    <context>{context}<context>
    Question:{input}
"""
)

# def create_vector_embedding():
#     if "vectors" not in st.session_state: #Making sure the llm has some kind of streamlit session memory capsule where it could keep everything together
#         st.session_state.embeddings = OllamaEmbeddings()
#         st.session_state.loader = PyPDFDirectoryLoader("research_papers") #Data Ingestion
#         st.session_state.docs = st.session_state.loader.load() #Data Loading
#         st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
#         st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs[:50]) #Split first 50 documents (pages)
#         st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)

def create_vector_embedding():
    """
    Create embeddings + FAISS vector store once
    and cache them in Streamlit session state.
    """

    # Step 1: Do nothing if vectors already exist
    if "vectors" in st.session_state:
        return

    # Step 2: Create embedding model (Ollama)
    # ollama pull nomic-embed-text (Run this before running streamlit)
    st.session_state.embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Step 3: Load PDFs from directory
    pdf_loader = PyPDFDirectoryLoader("research_papers")
    documents = pdf_loader.load()

    # Step 4: Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunked_documents = splitter.split_documents(documents[:50])

    # Step 5: Create FAISS vector store
    st.session_state.vectors = FAISS.from_documents(
        chunked_documents,
        st.session_state.embeddings
    )

    # Optional: store intermediate objects for debugging
    st.session_state.docs = documents
    st.session_state.final_documents = chunked_documents

user_prompt = st.text_input("Enter your query from the research paper")

if "vectors" not in st.session_state:
    if st.button("Document Embedding"):
        with st.spinner("Creating vector database..."):
            create_vector_embedding()
        st.success("Vector Database is ready")
else:
    st.success("Vector Database already created")

if user_prompt:
    if "vectors" not in st.session_state:
        st.warning("Please click 'Document Embedding' first.")
        st.stop()
    
    document_chain=create_stuff_documents_chain(llm, prompt) #Create a chain for passing a list of documents to the model - how? - The {context} we gave in prompt
    retriever = st.session_state.vectors.as_retriever() #To access vector DB we use as_retriever
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    start = time.process_time()
    response = retrieval_chain.invoke({'input': user_prompt})
    print(f"Response Time : {time.process_time()-start}")

    st.write(response['answer'])

    # Optional
    with st.expander("Document similarity search"):
        for i, doc in enumerate(response['context']):
            st.write(doc.page_content)
            st.write("-------------------------------------------------------------------------------")

# with st.sidebar:
#     if st.button("Reset Vector Database"):
#         st.session_state.pop("vectors", None)
#         st.session_state.pop("embeddings", None)
#         st.session_state.pop("docs", None)
#         st.session_state.pop("final_documents", None)
#         st.rerun()
