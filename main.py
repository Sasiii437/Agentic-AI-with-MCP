import asyncio
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

import uvicorn
from client_std import init_mcp, shutdown_mcp
from dyna_graph import run_agent_graph
import json

# ---------------- Lifespan ----------------
from client_std import init_mcp, shutdown_mcp

app = FastAPI()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    await init_mcp()
    yield
    # Shutdown
    await shutdown_mcp()


# app = FastAPI(lifespan=lifespan)

# ---------------- App ----------------
app = FastAPI(title="Multi-Agent Workflow API", lifespan=lifespan)

# Mount static folder
app.mount("/static", StaticFiles(directory="static"), name="static")

# Serve Chat UI
@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

# Chat endpoint with streaming
@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    user_input = data.get("user_input", "")

    async def char_stream():
        # for ch in f"Echo: {user_input}":
        #     yield ch
        #     await asyncio.sleep(0.05)
        async for chunk in run_agent_graph(user_input):
            yield chunk +"\n" 
            await asyncio.sleep(0.05)

    # async def event_generator():
    #     for ch in f"Echo: {user_input}":
    #         yield ch
    #         await asyncio.sleep(0.05)

    return StreamingResponse(char_stream(), media_type="text/plain")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

