import os
from typing import Any,Dict
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from langchain.tools import tool
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import ToolMessage

load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = PineconeVectorStore(index_name=os.environ.get("INDEX_NAME"), embedding=embeddings)

model = init_chat_model(
    model="google_genai:gemini-3.5-flash-lite",
    temperature=0.7,
)

@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
  """
  Retrieve relevant documentation to help answer user queries about Langchain
  """
  retrieved_docs = vectorstore.as_retriever().invoke(query,k=4)

  serialized = "\n\n".join(
    (f"Source: {doc.metadata.get("source","Unknown")}\n\n Content:{doc.page_content}") 
    for doc in retrieved_docs
  )
  return serialized,  retrieved_docs


def run_llm(query: str) -> Dict[str,Any]:
  """
  Run the RAG pipeline to answer a query using retrieved documentation

  Args:
    query: The user's question

  Returns:
    Dictionary containing:
        - answer: the generated answer
        - context: List of retrieved documents
  """

  system_prompt = (
      "You are a helpful AI assistant that answers questions about LangChain documentation. "
      "You have access to a tool that retrieves relevant documentation. "
      "Use the tool to find relevant information before answering questions. "
      "Always cite the sources you use in your answers. "
      "If you cannot find the answer in the retrieved documentation, say so."
  )
  agent = create_agent(model,tools=[retrieve_context],system_prompt=system_prompt)
  messages = [
    {
      "role":"user",
      "content":query
    }
  ]

  response = agent.invoke({"messages":messages})
  raw_answer = response["messages"][-1].content
  if isinstance(raw_answer, list):
      answer = "\n".join(
          block["text"]
          for block in raw_answer
          if isinstance(block, dict) and block.get("type") == "text"
      )
  else:
      answer = str(raw_answer)
  context_docs = []
  for message in response["messages"]:
    if isinstance(message, ToolMessage):
      if isinstance(message.artifact, list):
          context_docs.extend(message.artifact)
  return {
    "answer":answer,
    "context":context_docs
  }


if __name__ == "__main__":
  res = run_llm(query="What are deep agents")
  print(res)