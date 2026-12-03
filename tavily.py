import asyncio
import os
import ssl
from typing import Any, Dict, List

from logger import *
import certifi
from langchain_tavily import TavilyExtract, TavilyMap

from dotenv import load_dotenv

load_dotenv()

# Configure SSL context
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

tavily_map = TavilyMap(
      max_depth=3,        # Crawl up to 3 levels deep
      max_breadth=15,     # Follow up to 15 links per page
      max_pages=50        # Limit to 50 total pages for demo
  )
tavily_extract = TavilyExtract()

def chunk_urls(urls: List[str], chunk_size:int = 20) -> List[List[str]]:
  chunks = []
  for i in range(0,len(urls),chunk_size):
    chunk = urls[i:i+chunk_size]
    chunks.append(chunk)
  return chunks


async def extract_batch(urls: List[str], batch_num: int) -> List[Dict[str, Any]]:
    """Extract documents from a batch of URLs."""
    try:
        log_info(f"🔄 Processing batch {batch_num} with {len(urls)} URLs", style="blue")
        docs = await tavily_extract.ainvoke(input={"urls": urls})
        results = docs.get('results', [])
        log_info(f"✅ Batch {batch_num} completed - extracted {len(results)} documents", style="green")
        return results
    except Exception as e:
        log_error(f"❌ Batch {batch_num} failed: {e}", style="red")
        return []



async def main():
  log_info("DOCUMENTAION INGESTION PIPELINE")

  log_info(
    " TavilyMap: Starting to map"
  )
  
  site_map = tavily_map.invoke("https://python.langchain.com/")
  log_success(f"TavilyMap: Successfully mapped {len(site_map["results"])}")

  urls = site_map["results"]
  url_batches = chunk_urls(urls,chunk_size=20)
  log_info(
    f"URL Preprocessing: Split { len(urls)} URLS into {len(url_batches)} batches "
  )




if __name__ == "__main__":
  asyncio.run(main())