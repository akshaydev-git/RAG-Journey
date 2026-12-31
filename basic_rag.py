from dotenv import load_dotenv
from pathlib import Path
from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
import time


load_dotenv(override=True)

RAG_PROMPT = """Answer the question using ONLY the context below.
If the context doesn't contain the answer, say you don't know.

Context:
{context}

Question: {question}

Answer:"""


def ask_naive_llm(question)->str:


    llm=ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

    start=time.perf_counter()
    response=llm.invoke(question)
    end=time.perf_counter()

    return f"Question :{question} \n Answer:{response.text} \n Response Time:{end-start}"

# Question="who is the prime minister of India"
# print(ask_naive_llm(Question))


DATA_DIR=Path(__file__).resolve().parent/"data"

def build_store()->InMemoryVectorStore:

    embeddings=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store=InMemoryVectorStore(embedding=embeddings)

    docs,metadatas=[],[]
    for path in sorted(DATA_DIR.glob("*.md")):
        docs.append(path.read_text(encoding="utf-8"))
        metadatas.append({"source":path.name})

    vector_store.add_texts(docs,metadatas)
    print(f"Indexed {len(docs)} documents from {DATA_DIR}")

    return vector_store 

def ask_rag(store:InMemoryVectorStore,Question:str,k:int)->str:
    results=store.similarity_search_with_score(query=Question,k=k)

    for doc,score in results:
        print(f"Score={score} content={doc.page_content}")

    context="\n\n --- \n\n".join(doc.page_content for doc , _ in results  )
    prompt=RAG_PROMPT.format(context=context,question=Question)

    return ask_naive_llm(prompt)

store=build_store()
# Understand the difference between the answer of the question using rag and without rag
print(ask_rag(store=store,Question="fullform of  rag?",k=1))

print(ask_naive_llm("full form of rag"))













