"""Retriever: Vector search + BM25 Keyword search, merged"""
import re
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from config import BM25_WEIGHT,FETCH_K,USE_HYBRID,VECTOR_WEIGHT
from ingest import get_vectorstore

def tokenize(text):
    """Lowercase words/numbers,so nsp and NSP match each other"""
    return re.findall(r"\w+",text.lower())

def build_retriever():
    db = get_vectorstore()
    vector_retriever = db.as_retriever(search_kwargs={"k":FETCH_K})
    if not USE_HYBRID:
        return vector_retriever
    
    #BM25 lives in memory,so rebuild it from chunks stored in Chroma
    stored = db.get()
    docs = [
        Document(page_content=text,metadata=meta)
        for text, meta in zip(stored["documents"], stored["metadatas"])
        ]
    bm25_retriever = BM25Retriever.from_documents(
        docs,k=FETCH_K,preprocess_func=tokenize
    )
    
    #Ensemble retriever runs both and merges them with Reciprocal Rank Fusion
    return EnsembleRetriever(retrievers=[vector_retriever,bm25_retriever],
        weights=[VECTOR_WEIGHT,BM25_WEIGHT],)