from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import chromadb
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import PyPDF2
import docx
import io
import os
import logging
from datetime import datetime

# --- Configuration ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CHROMA_PATH = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "documents"
LLM_MODEL = "llama3"

# --- FastAPI App Initialization ---
app = FastAPI(title="RAG Q&A API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pydantic Models ---
class QuestionRequest(BaseModel):
    question: str
    top_k: Optional[int] = 3

class QuestionResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

class UploadResponse(BaseModel):
    message: str
    files_processed: int
    chunks_created: int

class StatsResponse(BaseModel):
    document_count: int
    status: str

# --- Global Resources ---
# These are initialized on startup to avoid loading them on every request
embeddings = None
chroma_client = None

# --- Dependency Injection for ChromaDB ---
def get_chroma_client():
    """Dependency to get a ChromaDB client."""
    return chroma_client

def get_vectorstore():
    """Dependency to get the LangChain Chroma vectorstore."""
    if chroma_client is None or embeddings is None:
        raise HTTPException(status_code=503, detail="Vectorstore not initialized")
    
    return Chroma(
        client=chroma_client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )

# --- FastAPI Events ---
@app.on_event("startup")
async def startup_event():
    """Initialize global resources on startup."""
    global embeddings, chroma_client
    logger.info("Initializing embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )
    logger.info("Initializing ChromaDB client...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    logger.info("API startup complete.")

# --- Text Extraction Logic ---
def extract_text(file_content: bytes, filename: str) -> str:
    """Extract text from various file types."""
    if filename.endswith('.pdf'):
        try:
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
            return "".join(page.extract_text() for page in pdf_reader.pages)
        except Exception as e:
            logger.error(f"Error reading PDF {filename}: {e}")
            return ""
    elif filename.endswith('.docx'):
        try:
            doc = docx.Document(io.BytesIO(file_content))
            return "\n".join(para.text for para in doc.paragraphs)
        except Exception as e:
            logger.error(f"Error reading DOCX {filename}: {e}")
            return ""
    elif filename.endswith('.txt'):
        return file_content.decode('utf-8', errors='ignore')
    else:
        return ""

# --- API Endpoints ---
@app.get("/")
async def root():
    return {"message": "RAG Q&A API is running", "status": "active"}

@app.post("/upload", response_model=UploadResponse)
async def upload_documents(
    files: List[UploadFile] = File(...),
    vectorstore: Chroma = Depends(get_vectorstore)
):
    """Upload and process documents."""
    all_texts = []
    metadata_list = []
    
    for file in files:
        content = await file.read()
        text = extract_text(content, file.filename)
        if not text:
            continue
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, length_function=len
        )
        chunks = text_splitter.split_text(text)
        
        for i, chunk in enumerate(chunks):
            all_texts.append(chunk)
            metadata_list.append({
                "source": file.filename, "chunk_id": i, "total_chunks": len(chunks)
            })
            
    if not all_texts:
        raise HTTPException(status_code=400, detail="No processable documents found")
    
    vectorstore.add_texts(texts=all_texts, metadatas=metadata_list)
    
    return UploadResponse(
        message="Documents uploaded successfully",
        files_processed=len(files),
        chunks_created=len(all_texts)
    )

@app.post("/query", response_model=QuestionResponse)
async def query_documents(
    request: QuestionRequest,
    vectorstore: Chroma = Depends(get_vectorstore)
):
    """Query the document collection."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": request.top_k})
    
    template = """Use the following pieces of context to answer the question at the end. 
    If you don't know the answer, just say that you don't know.
    Context: {context}
    Question: {question}
    Answer: """
    QA_PROMPT = PromptTemplate.from_template(template)
    
    llm = Ollama(model=LLM_MODEL, temperature=0.7)
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_PROMPT}
    )
    
    result = qa_chain({"query": request.question})
    
    sources = [
        {"content": doc.page_content, "metadata": doc.metadata}
        for doc in result['source_documents']
    ]
    
    return QuestionResponse(answer=result['result'], sources=sources)

@app.delete("/clear")
async def clear_database(client: chromadb.ClientAPI = Depends(get_chroma_client)):
    """Clear all documents from the database collection."""
    try:
        client.delete_collection(name=COLLECTION_NAME)
        client.create_collection(name=COLLECTION_NAME) # Recreate for future use
        return {"message": f"Collection '{COLLECTION_NAME}' cleared successfully"}
    except Exception as e:
        logger.error(f"Error clearing collection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats", response_model=StatsResponse)
async def get_stats(client: chromadb.ClientAPI = Depends(get_chroma_client)):
    """Get database statistics."""
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
        count = collection.count()
        return StatsResponse(document_count=count, status="active")
    except Exception:
        # If collection doesn't exist, count is 0
        return StatsResponse(document_count=0, status="empty")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

