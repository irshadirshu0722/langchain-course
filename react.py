from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

load_dotenv()
@tool
def triple(num:float) -> float:
    """Triples the input number."""
    return num * 3



tools = [TavilySearch(max_results=1),triple]

llm = ChatGoogleGenerativeAI(model="gemini-1.5-lite", temperature=0.2, tools=tools)
