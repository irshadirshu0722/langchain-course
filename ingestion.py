import os

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv()

print(os.environ["PINECONE_API_KEY"])

loader = UnstructuredLoader(
    file_path="myprofile.txt",
    chunking_strategy="basic",
    max_characters=1000000,
    include_orig_elements=False,
)

documents = loader.load()

print("Original documents:", len(documents))

text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)

splits = text_splitter.split_documents(documents)

print("Final chunks:", len(splits))

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001", api_key=os.environ["GOOGLE_API_KEY"]
)
print("ingesting")

PineconeVectorStore.from_documents(
    splits, embeddings, index_name=os.environ["INDEX_NAME"]
)
