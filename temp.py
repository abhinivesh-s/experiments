faq_generation_system/
│
├──  GGG_Generation_Pipeline.ipynb   # The main notebook to run everything
│
├── config.py                       # Configuration: API keys, model names, paths
├── requirements.txt                # Project dependencies
│
├── src/
│   ├── __init__.py
│   ├── schemas.py                  # Data structures (dataclasses)
│   ├── data_ingestion.py           # Fetching, cleaning, chunking logic
│   ├── vectorization.py            # Embedding and vector database logic
│   ├── generation.py               # Question/Answer generation logic
│   └── validation.py               # Fact-checking and validation logic



# config.py

import os
from dotenv import load_dotenv

# Load environment variables from a .env file (for API keys)
load_dotenv()

# --- API Keys ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# --- Model Configurations ---
EMBEDDING_MODEL = "text-embedding-3-small"
GENERATION_MODEL = "gpt-4-turbo"
VALIDATION_MODEL = "gpt-4"

# --- Data Ingestion Settings ---
CHUNK_SIZE = 500  # Number of characters per chunk
CHUNK_OVERLAP = 75 # Number of characters to overlap between chunks

# --- Vector Store Settings ---
VECTOR_STORE_PATH = "vector_store/faiss_index"

# --- Source Data ---
# List of documents to be processed
DOCUMENTS_TO_PROCESS = [
    {
        "document_id": "expedia-bengaluru-guide-d6053307",
        "url": "https://www.expedia.co.in/Bengaluru-Hotels.d6053307.Travel-Guide-Hotels",
        "destination_name": "Bengaluru",
        "document_type": "Travel Guide",
        "source_id": "expedia_guides"
    },
    # Add more documents here...
]

SOURCE_METADATA_MAP = {
    "expedia_guides": {
        "source_id": "expedia_guides",
        "name": "Expedia Travel Guides",
        "source_type": "WEB",
        "trust_score": 0.7,
        "update_frequency": "WEEKLY"
    }
    # Add more sources here...
}```

#### 3. `src/schemas.py`
This file contains your structured data models.

```python
# src/schemas.py

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Literal, Optional

# Using the rich metadata structures we designed previously

@dataclass
class SourceMetadata:
    source_id: str
    name: str
    source_type: Literal['WEB', 'DATABASE', 'API', 'FILE']
    trust_score: float
    update_frequency: Literal['LIVE', 'DAILY', 'WEEKLY', 'STATIC']

@dataclass
class DocumentMetadata:
    document_id: str
    source_id: str
    url: str
    destination_name: str
    document_type: Literal['Travel Guide', 'Hotel Policy', 'User Review', 'Itinerary', 'News']
    language: str = 'en'
    processed_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

@dataclass
class DocumentChunk:
    chunk_id: str
    content: str
    chunk_number: int
    document: DocumentMetadata
    source: SourceMetadata
    # You can re-add entities, keywords etc. here as needed
    
    
    
 # src/data_ingestion.py

import requests
from bs4 import BeautifulSoup
import spacy
import uuid
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter

from src.schemas import DocumentChunk, DocumentMetadata, SourceMetadata
import config

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

def fetch_and_clean_html(url: str) -> str:
    """Fetches and cleans HTML from a URL, returning only the main text."""
    try:
        response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'})
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        for script_or_style in soup(["script", "style", "nav", "footer", "header"]):
            script_or_style.decompose()
        text = soup.body.get_text(separator='\n', strip=True)
        return "\n".join(line for line in text.splitlines() if line.strip())
    except requests.RequestException as e:
        print(f"Error processing {url}: {e}")
        return ""

def run_ingestion_pipeline() -> List[DocumentChunk]:
    """
    Main function to orchestrate the ingestion of all documents defined in config.
    """
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP
    )

    for doc_info in config.DOCUMENTS_TO_PROCESS:
        source_info = config.SOURCE_METADATA_MAP[doc_info["source_id"]]
        
        doc_meta = DocumentMetadata(**doc_info)
        source_meta = SourceMetadata(**source_info)
        
        print(f"Processing document: {doc_meta.url}")
        clean_text = fetch_and_clean_html(doc_meta.url)
        
        if not clean_text:
            continue
            
        text_chunks = text_splitter.split_text(clean_text)
        
        for i, text_content in enumerate(text_chunks):
            chunk = DocumentChunk(
                chunk_id=str(uuid.uuid4()),
                content=text_content,
                chunk_number=i + 1,
                document=doc_meta,
                source=source_meta
            )
            all_chunks.append(chunk)
            
    print(f"Ingestion complete. Created {len(all_chunks)} chunks from {len(config.DOCUMENTS_TO_PROCESS)} documents.")
    return all_chunks
  
  
  
  # src/vectorization.py

from langchain.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
from typing import List

from src.schemas import DocumentChunk
import config
import pickle

def create_and_store_embeddings(chunks: List[DocumentChunk]):
    """Creates embeddings for the chunks and saves them to a local FAISS index."""
    embeddings = OpenAIEmbeddings(model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY)
    
    # LangChain's FAISS class expects a list of 'Document' objects
    # We store the rich metadata in the 'metadata' attribute of each Document
    langchain_docs = []
    for chunk in chunks:
        doc = Document(
            page_content=chunk.content,
            metadata={
                "chunk_id": chunk.chunk_id,
                "url": chunk.document.url,
                "destination": chunk.document.destination_name,
                "document_type": chunk.document.document_type,
                "source_name": chunk.source.name,
                "trust_score": chunk.source.trust_score
            }
        )
        langchain_docs.append(doc)

    print(f"Creating vector store from {len(langchain_docs)} documents...")
    vector_store = FAISS.from_documents(langchain_docs, embeddings)
    
    # Save the vector store locally
    vector_store.save_local(config.VECTOR_STORE_PATH)
    print(f"Vector store saved to: {config.VECTOR_STORE_PATH}")
    return vector_store

def load_vector_store():
    """Loads the vector store from the local path."""
    embeddings = OpenAIEmbeddings(model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY)
    try:
        print(f"Loading vector store from: {config.VECTOR_STORE_PATH}")
        return FAISS.load_local(config.VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        print(f"Failed to load vector store: {e}")
        return None
      
      
# src/generation.py

from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema import StrOutputParser

import config

def get_rag_chain(vector_store):
    """Creates a Retrieval-Augmented Generation chain."""
    llm = ChatOpenAI(model_name=config.GENERATION_MODEL, temperature=0, api_key=config.OPENAI_API_KEY)
    retriever = vector_store.as_retriever()

    prompt_template = """
    You are an expert travel assistant. Your task is to answer the user's question accurately and concisely based ONLY on the context provided.
    Do not use any information outside of the given context. If the context does not contain the answer, state that you don't have enough information.
    
    CONTEXT:
    {context}
    
    QUESTION:
    {question}
    
    ANSWER:
    """
    
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    # This is the RAG chain
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain
  
  
 # src/validation.py
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
import config

def check_faithfulness(question: str, answer: str, context: str) -> bool:
    """
    Uses an LLM to check if the answer is factually supported by the context.
    This is a basic form of validation.
    """
    llm = ChatOpenAI(model_name=config.VALIDATION_MODEL, temperature=0, api_key=config.OPENAI_API_KEY)
    
    prompt_template = """
    You are a meticulous fact-checker. Your task is to determine if the provided 'Answer' is fully supported by the 'Context'.
    Respond with only 'Yes' or 'No'. Do not provide any explanation.

    Context:
    {context}

    Question:
    {question}

    Answer:
    {answer}
    
    Is the Answer fully supported by the Context? (Yes/No):
    """
    
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question", "answer"])
    
    chain = prompt | llm | (lambda x: "yes" in x.content.lower())
    
    is_faithful = chain.invoke({
        "context": context,
        "question": question,
        "answer": answer
    })
    
    return is_faithful
  
  
  {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Automated FAQ Generation Pipeline\n",
    "\n",
    "This notebook orchestrates the entire RAG pipeline, from data ingestion to answer generation and validation. It uses the modular code defined in the `src/` directory."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 0: Setup\n",
    "\n",
    "Install dependencies, import modules, and set up API keys. Create a `.env` file in the root directory and add your `OPENAI_API_KEY`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "!pip install -r requirements.txt\n",
    "\n",
    "import os\n",
    "from dotenv import load_dotenv\n",
    "\n",
    "# Import our custom modules\n",
    "from src.data_ingestion import run_ingestion_pipeline\n",
    "from src.vectorization import create_and_store_embeddings, load_vector_store\n",
    "from src.generation import get_rag_chain\n",
    "from src.validation import check_faithfulness\n",
    "\n",
    "load_dotenv()\n",
    "assert os.getenv(\"OPENAI_API_KEY\"), \"Please set your OPENAI_API_KEY in a .env file\""
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 1: Data Ingestion and Preprocessing\n",
    "\n",
    "Fetch data from the sources defined in `config.py`, clean it, and chunk it into manageable pieces."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "processed_chunks = run_ingestion_pipeline()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 2: Embedding and Vector Store Creation\n",
    "\n",
    "Convert the processed text chunks into vector embeddings and store them in a FAISS vector database for efficient retrieval."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "vector_store = create_and_store_embeddings(processed_chunks)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 3: Load Vector Store and Initialize RAG Chain\n",
    "\n",
    "Load the created vector store from disk and prepare the RAG chain for answering questions."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "vector_store = load_vector_store()\n",
    "if vector_store:\n",
    "    rag_chain = get_rag_chain(vector_store)\n",
    "else:\n",
    "    print(\"Could not load vector store. Please run Step 2 first.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 4: Ask a Question!\n",
    "\n",
    "Now you can ask questions related to the content of the ingested documents."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "question = \"What are some popular places to visit in Bengaluru?\"\n",
    "\n",
    "# The chain automatically retrieves context and generates the answer\n",
    "answer = rag_chain.invoke(question)\n",
    "\n",
    "print(f\"Q: {question}\")\n",
    "print(f\"A: {answer}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Step 5: Validate the Answer (Optional but Recommended)\n",
    "\n",
    "To ensure the model isn't hallucinating, we can validate its answer against the retrieved context."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# First, let's retrieve the context manually to see what the model used\n",
    "retriever = vector_store.as_retriever()\n",
    "retrieved_docs = retriever.invoke(question)\n",
    "context = \"\\n\".join([doc.page_content for doc in retrieved_docs])\n",
    "\n",
    "print(\"--- RETRIEVED CONTEXT ---\")\n",
    "print(context)\n",
    "print(\"-------------------------\")\n",
    "\n",
    "# Now, check for faithfulness\n",
    "is_faithful = check_faithfulness(question, answer, context)\n",
    "\n",
    "print(f\"\\nIs the answer supported by the context? {'Yes' if is_faithful else 'No'}\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}
