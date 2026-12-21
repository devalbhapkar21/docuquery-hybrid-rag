"""Retrieve chunks, ask the LLM, return the answer and its sources"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from config import CHAT_MODEL,TOP_K

prompt = ChatPromptTemplate.from_messages([
      ("system",
     "Answer the question using ONLY the numbered context excerpts. "
     "Cite the excerpts you used like [1] or [2]. "
     "If the answer is not in the excerpts, say you couldn't find it in the "
     "provided documents. Do not guess. "
     "Write any math in plain text, not LaTeX."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

def answer_question(retriever,question):
    #Langchain "chain": prompt -> model -> plain text
    chain = prompt | ChatOpenAI(model=CHAT_MODEL,temperature=0) | StrOutputParser()
    docs = retriever.invoke(question)[:TOP_K]
    context = "\n\n".join(
         f"[{i}] ({d.metadata['source']}, page {d.metadata['page'] + 1})\n{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )
    answer = chain.invoke({"context": context, "question": question})
    return answer, docs