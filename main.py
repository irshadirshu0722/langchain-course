import os
from operator import itemgetter

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langsmith import traceable

load_dotenv()
print("initializing components")

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.7,
)
vectorStore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embeddings
)

retriever = vectorStore.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template("""
  Answer the question based only on the following context:

  {context}

  Question:{question}
  
  Provide a detailed answer:
""")


@traceable(name="Format docs")
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


@traceable(name="retrieval_chain_without_lcel")
def retrieval_chain_without_lcel(query: str):
    """
    Simple retrial chain without LCEL.
    Manually retrieved documents, formats them, and generates a response.
    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No Async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """
    docs = retriever.invoke(query)
    context = format_docs(docs)
    messages = prompt_template.format_messages(context=context, question=query)
    response = llm.invoke(messages)
    return response.content


# ============================================================================
# IMPLEMENTATION 2: With LCEL (LangChain Expression Language) - BETTER APPROACH
# ============================================================================


def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """

    chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return chain


if __name__ == "__main__":
    print("Retrieving...")

    query = "what is the height and weight of Muhammed Irshad . Say answer in single sentance"
    # Option Raw invocation without RAG
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")
    print("\n" + "=" * 70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\n Answer:")
    print(result_raw.content[0]["text"])

    print("\n" + "=" * 70)
    print("IMPLEMENTATION 1: Use Implementation without LCEL")
    print("\n" + "=" * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print(result_without_lcel)

    print("\n" + "=" * 70)
    print("IMPLEMENTATION 2: Use Implementation with LCEL")
    print("\n" + "=" * 70)
    chain = create_retrieval_chain_with_lcel()
    result_with_lcel = chain.invoke({"question": query})
    print(result_with_lcel)
