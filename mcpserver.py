from mcp.server.fastmcp import FastMCP
import datetime
from dotenv import load_dotenv
import os
import httpx
from fastapi import HTTPException, UploadFile
import fitz 
# import re

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API")
TAVILY_SEARCH_URL = "https://api.tavily.com/search"

async def search_tavily(query: str) -> dict:
    """Performs a Tavily web search and returns 5 results."""
    if not TAVILY_API_KEY:
        return {"error": "Tavily API key is missing. Set it in your .env file."}

    payload = {
        "query": query,
        "topic": "general",
        "search_depth": "basic",
        "chunks_per_source": 3,
        "max_results": 5,  # Fixed 
        "time_range": None,
        "days": 3,
        "include_answer": True,
        "include_raw_content": False,
        "include_images": False,
        "include_image_descriptions": False,
        "include_domains": [],
        "exclude_domains": []
    }

    headers = {
        "Authorization": f"Bearer {TAVILY_API_KEY}",
        "Content-Type": "application/json"
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(TAVILY_SEARCH_URL, json=payload, headers=headers, timeout=30.0)
        response.raise_for_status()
        return response.json()
    


server = FastMCP("Mine_First")

@server.tool()
def get_system_time(format: str = "%Y-%m-%d %H:%M:%S"):
    """ Returns the current date and time of the system in the specified format """

    current_time = datetime.datetime.now()
    formatted_time = current_time.strftime(format)
    return formatted_time

@server.tool()
async def search_agent(query:str):
    """ Returns the web search results , you can get to know most recent or current updates through the web search results """
    results = await search_tavily(query)

    if isinstance(results, dict):
        return {"results": results.get("results", [])}  # Ensure always returning a dictionary
    else:
        return {"error": "Unexpected Tavily response format"}

@server.tool()
async def extract_pdf(file: UploadFile) -> dict:
    """ Streams in a PDF, extracts all text, and returns it. """
    # 1. Validate incoming file type
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only application/pdf is supported")

    # 2. Read the bytes
    content = await file.read()

    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF too large (max 5 MB)")
    # 3. Open & extract within a context manager (auto-closes the doc)
    try:
        with fitz.open(stream=content, filetype="pdf") as doc:
            page_texts = [page.get_text() for page in doc]
            full_text = " ".join(page_texts)
    except Exception as e:
        # 4. Surface any parsing errors cleanly
        raise HTTPException(status_code=422, detail=f"Failed to parse PDF: {e}")

    # 5. Return structured JSON for the agent
    return {"extracted_text": full_text}


if __name__=="__main__":
    server.run(transport="streamable-http",mount_path="/mcp")