"""Run with python main.py, commands 'ingest' rebuilds the database, 'test' run questions.txt 'exit'"""
 
import os
import sys
from pathlib import Path
 
from ingest import get_vectorstore,ingest
from qa import answer_question
from retriever import build_retriever

def show(retriever,question):
    answer,docs = answer_question(retriever,question)
    print("\nAnswer:\n"+answer)
    print("\nTop sources:")
    for i,d in enumerate(docs,start=1):
        snippet = d.page_content[:200].replace("\n"," ")
        print(f"[{i}]{Path(d.metadata['source']).name} | page{d.metadata['page'] +1}"
              f"|chunk starts at char {d.metadata['start_index']}")
        print(f"      \"{snippet}...\"")
    print()
    
    
def main():
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not set. Save it to .env file")
    
    if not get_vectorstore().get()["ids"]:        #empty database -> first run
        ingest()
    
    retriever = build_retriever()
    
    print("Ask a question(type 'test' to run questions.txt,'exit' to quit)")
    while True:
        question = input("\n>").strip()
        if not question:
            continue
        if question.lower() == "exit":
            break
        if question.lower() == "ingest":
            ingest()
            retriever = build_retriever()
        elif question.lower() == "test":
            for n,q in enumerate(Path("questions.txt").read_text().splitlines(), start=1):
                if q.strip():
                    print("=" * 70 + f"\nQ{n}: {q}")
                    show(retriever, q)
        else:
            show(retriever, question)
            
if __name__ == "__main__":
    main()