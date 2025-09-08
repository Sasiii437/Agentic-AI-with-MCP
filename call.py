from client_std import run_agent
import asyncio

def nor():
    tool=asyncio.run(run_agent())
    print(tool)

if __name__=="__main__":
    nor()