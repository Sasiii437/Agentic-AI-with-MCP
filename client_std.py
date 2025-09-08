from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters
from langchain_mcp_adapters.tools import load_mcp_tools

# Global session + tools cache
mcp_session: ClientSession | None = None
mcp_tools = None
client_ctx = None  # keep the context alive

server_params = StdioServerParameters(command="python", args=["mcpserver_2.py"])

async def init_mcp():
    """
    Initialize MCP session and load tools once.
    Call this ONCE at FastAPI / app startup.
    """
    global mcp_session, mcp_tools, client_ctx

    if mcp_session is not None:  # already initialized
        return mcp_tools

    # Use async context manager properly
    client_ctx = stdio_client(server_params)
    read, write = await client_ctx.__aenter__()

    mcp_session = ClientSession(read, write)
    await mcp_session.__aenter__()
    await mcp_session.initialize()

    print("✅ MCP Session Initialized.")
    mcp_tools = await load_mcp_tools(mcp_session)

    return mcp_tools


async def get_tools():
    """
    Return cached tools.
    """
    global mcp_tools
    if mcp_tools is None:
        return await init_mcp()
    return mcp_tools


async def shutdown_mcp():
    """
    Gracefully close the session.
    Call this at FastAPI shutdown.
    """
    global mcp_session, client_ctx
    if mcp_session:
        await mcp_session.__aexit__(None, None, None)
        mcp_session = None
    if client_ctx:
        await client_ctx.__aexit__(None, None, None)
        client_ctx = None
