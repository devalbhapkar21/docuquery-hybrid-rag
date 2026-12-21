""" Load PDFs: split into chunks -> embed -> store in Chroma DB"""

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (CHUNK_SIZE,CHUNK_OVERLAP,CHROMA_DIR,COLLECTION_NAME,EMBED_MODEL,PDF_DIR)

def get_vectorstore():
    """Open or create Chroma DB used by ingest and retrieval"""
    return Chroma(
        collection_name = COLLECTION_NAME,
        embedding_function = OpenAIEmbeddings(model = EMBED_MODEL),
        persist_directory = CHROMA_DIR,
        collection_metadata = {"hnsw : space":"cosine"}
    )
    
    

def ingest():
    #Load One doc per page, with metadata{source,page}
    pages = DirectoryLoader(
        PDF_DIR,glob="*.pdf",loader_cls=PyPDFLoader,silent_errors=True).load()
    if not pages:
        raise FileNotFoundError (f" No readable pdfs found in {PDF_DIR}/")
    
    #Split each page separately, so each page number stays exact
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP,
        add_start_index = True  #saves chunk's character position in the page
    ) 
    
    chunks = splitter.split_documents(pages)
    print(f"Loaded {len(pages)} pages -> {len(chunks)} chunks. Embedding....")
    
    #Embed + store: start from a clean DB, then add all the chunks
    get_vectorstore().delete_collection()
    get_vectorstore().add_documents(chunks)
    print("Done. Database ready")


if __name__ == "__main__":
    ingest()
