import json
import os
from operator import itemgetter

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# 1. Load persisted vector data
with open("react_store.json", "r", encoding="utf-8") as f:
    data = json.load(f)


# 2. Initialize embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# 3. Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.7,
)


# 4. Restore InMemoryVectorStore
vector_store = InMemoryVectorStore(embedding=embeddings)
vector_store.store = data


# 5. Create retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 3})


# 6. Create prompt template
prompt_template = ChatPromptTemplate.from_template("""
    Answer the question based only on the following context.

    Context:
    {context}

    Question:
    {question}

    Provide a detailed answer.
    If the answer is not available in the context,
    say that you don't know.
    """)


# 7. Format retrieved documents
def format_docs(docs):
    print("Context:")
    print("\n\n".join(doc.page_content for doc in docs))
    return "\n\n".join(doc.page_content for doc in docs)


# 8. Create LCEL retrieval chain
def create_retrieval_chain_with_lcel():

    chain = (
        RunnablePassthrough.assign(
            context=(itemgetter("question") | retriever | format_docs)
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return chain


rag_chain = create_retrieval_chain_with_lcel()

response = rag_chain.invoke({"question": "How to make apple juice"})

print("\nRAG Response:\n")
print(response)
