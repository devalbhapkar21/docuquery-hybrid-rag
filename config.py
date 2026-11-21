""" All settings in one place, so they are easier to tweak."""

from dotenv import load_dotenv
load_dotenv()

PDF_DIR = "data"
CHROMA_DIR = "chroma-db"
COLLECTION_NAME = "pdf_docs"

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

USE_HYBRID = True #True: Vector + BM25, False: vector search only
FETCH_K = 5  #CHunks each retriever fetches before merging
VECTOR_WEIGHT = 0.5   #Importance/weihtage of meaning based search
BM25_WEIGHT = 0.5    #Importance of keyword search
TOP_K = 3         #Chunks finally sent to LLM and cited


