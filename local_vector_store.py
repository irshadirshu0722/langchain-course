import json
import os

from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv()
loader = UnstructuredLoader(
    file_path="ReAct.pdf",
    chunking_strategy="basic",
    max_characters=1000000000000,
    include_orig_elements=False,
)
documents = loader.load()

text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)

splits = text_splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = InMemoryVectorStore.from_documents(
    documents=splits, embedding=embeddings
)

with open("react_store.json", "w", encoding="utf-8") as f:
    json.dump(vector_store.store, f)
