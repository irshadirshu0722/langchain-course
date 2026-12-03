import asyncio
import os
import ssl
from typing import Any,Dict,List
import re
import certifi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl,TavilyExtract,TavilyMap
from dotenv import load_dotenv
import requests
from langchain_core.documents import Document
from logger import *

load_dotenv()

ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# vectorstore = Chroma(persist_directory="chroma_db",embedding_function=embeddings)
vectorstore = PineconeVectorStore(index_name=os.environ.get("INDEX_NAME"), embedding=embeddings)

tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()

LLMS_TEXT = "https://docs.langchain.com/llms.txt"

def get_documentation_urls() -> List[str]:
  """Find every langchain python docs page through the site's llms.txt"""
  llms_text = requests.get(LLMS_TEXT,timeout=30).text
  python_line = next(line for line in llms_text.splitlines() if "Build / Python" in line)
  python_index = re.search(r"\((https://\S+?\.txt)\)",python_line).group(1)
  index = requests.get(python_index,timeout=30).text
  urls = re.findall(r"\((https://docs\.langchain\.com/\S+?\.md)\)",index)

  return [url for url in urls if "/oss/python" in url]

def chunk_urls(urls: List[str], chunk_size:int=20) -> List[List[str]]:
  """Split the URLs into batches for TavilyExtract"""
  return [urls[i:i+chunk_size] for i in range(0,len(urls),chunk_size)]

async def extract_batch(urls: List[str], batch_num:int) -> List[Dict[str,Any]]:
  log_info(f"TavilyExtract: Processing batch {batch_num} with {len(urls)} URLs")
  response = await tavily_extract.ainvoke(input={'urls':urls})
  results = response.get("results",[])
  log_success(f"TavilyExtract: Completed batch {batch_num} - {len(results)} pages")
  return results

async def async_extract(url_batches:List[List[str]]) -> List[Document]:
    """Extract all batches concurrently and trn each page into a langchain document"""
    log_header("DOCUMENT EXTRACTION PHASE")
    tasks = [extract_batch(batch, i+1) for i ,batch in enumerate(url_batches)]
    results = await asyncio.gather(*tasks,return_exceptions=True)

    all_docs = []
    for batch_num,batch_results in enumerate(results,start=1):
        if isinstance(batch_results, Exception):
            log_error(f"TavilyExtract: Batch {batch_num} failed - {batch_results}")
            continue
        for result in batch_results:
            if not result.get("raw_content"):
                log_warning(f"TavilyExtract: Skipping {result.get('url')} - no content")
                continue
            all_docs.append(
                Document(
                page_content=result["raw_content"],
                metadata={"source":result["url"]}
                )
            )
    log_success(f"TavilyExtract: Extraction {len(all_docs)} documents")
    return all_docs 

async def index_documents_async(
    documents: List[Document],
    batch_size: int = 500
):
    log_header("VECTOR STORAGE PHASE")

    total_documents = len(documents)

    log_info(
        f"VectorStore indexing: Preparing to add {total_documents} documents"
    )

    batches = [
        documents[i:i + batch_size]
        for i in range(0, total_documents, batch_size)
    ]

    total_batches = len(batches)

    log_info(f"Total batches: {total_batches}")

    async def add_batch(batch: List[Document], batch_num: int):
        try:
            await asyncio.to_thread(
                vectorstore.add_documents,
                batch
            )

            log_success(
                f"Batch {batch_num}/{total_batches} indexed "
                f"({len(batch)} documents)"
            )

            return True

        except Exception as e:
            log_error(
                f"Batch {batch_num}/{total_batches} failed: {e}"
            )
            return False

    results = await asyncio.gather(
        *[
            add_batch(batch, i + 1)
            for i, batch in enumerate(batches)
        ]
    )

    successful = sum(results)
    failed = total_batches - successful

    log_header("INDEXING SUMMARY")

    log_info(f"Total documents: {total_documents}")
    log_info(f"Total batches: {total_batches}")
    log_success(f"Successful batches: {successful}")

    if failed == 0:
        log_success("All documents successfully indexed!")
    else:
        log_error(f"Failed batches: {failed}")

async def main():
    """"""

    log_header("DOCUMENT INGESTION PIPELINE")

    log_info(f" llm.txt: Reading the documentation index from {LLMS_TEXT}",Colors.PURPLE)
    urls = get_documentation_urls()
    log_success(f"llm.txtx: Found {len(urls)} documentation pages")

    url_batches = chunk_urls(urls,chunk_size=20)

    all_docs = await async_extract(url_batches)

    log_header("DOCUMENT CHUNKING PHASE")
    log_info(
    f"Text Splitting: Processing {len(all_docs)} documents with 4000 chunk size and 200 overlap",Colors.YELLOW
    )
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000,chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(
    f"Text splitter: Created {len(splitted_docs)} chunks from {len(all_docs)} documents"
    )
    await index_documents_async(splitted_docs,500)



if __name__ == "__main__":
    asyncio.run(main())
