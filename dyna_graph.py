from typing import Annotated, Sequence, List, Literal 
from pydantic import BaseModel,Field
from langchain_core.messages import HumanMessage
from langchain_community.tools.tavily_search import TavilySearchResults 
from langgraph.types import Command,interrupt
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import create_react_agent 
from IPython.display import Image, display 
from dotenv import load_dotenv
import os
from mcp import ClientSession
from langchain_mcp_adapters.tools import load_mcp_tools
import asyncio
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage,SystemMessage,AIMessage
from client_std import get_tools
# from new_state import MyState 

load_dotenv()

go_api=os.getenv("GOOGLE_API")
#gemini-pro
#gemini-2.5-pro
llm=ChatGoogleGenerativeAI(model="gemini-2.5-pro",api_key=go_api)

class Supervisor(BaseModel):
    next: Literal["enhancer", "agentTools", "agent"] = Field(
        description="Determines which specialist to activate next in the workflow sequence: "
                    "'enhancer' when user input requires clarification, expansion, or refinement, "
                    "'agentTools' when additional facts, context, or data collection is necessary from web search  or current date time "
                    "'agent' when the user query is simple and easy to answer without any need for tools like any greet messages or simple information about any topic."
    )
    reason: str = Field(
        description="Detailed justification for the routing decision, explaining the rationale behind selecting the particular specialist and how this advances the task toward completion."
    )

def supervisor_node(state: MessagesState) -> Command[Literal["enhancer", "agentTools", "agent"]]:

    system_prompt = ('''
                 
        You are a workflow supervisor managing a team of three specialized agents: Prompt Enhancer, Agent with tools and Agent. Your role is to orchestrate the workflow by selecting the most appropriate next agent based on the current state and needs of the task. Provide a clear, concise rationale for each decision to ensure transparency in your decision-making process.

        **Team Members**:
        1. **Prompt Enhancer**:  You can use this agent for only first time . Consider this agent first when the user query is ambiguious and poorly defined queries. They clarify ambiguous requests, improve poorly defined queries, and ensure the task is well-structured before deeper processing begins.
        2. **Agent with tools**: Consider this when tools are required in which it has tools Specialized in information gathering through web search, fetching current date time .
        3. **Agent**: Consider this when the user query is simple to answer and where it does not require any further processing.
                      
        **Your Responsibilities**:
        1. Analyze each user request and agent response for completeness, accuracy, and relevance.
        2. Route the task to the most appropriate agent at each decision point.
        3. Maintain workflow momentum by avoiding redundant agent assignments.
        4. Continue the process until the user's request is fully and satisfactorily resolved.

        Your objective is to create an efficient workflow that leverages each agent's strengths while minimizing unnecessary steps, ultimately delivering complete and accurate solutions to user requests.
                 
    ''')
    
    messages = [
        {"role": "system", "content": system_prompt},  
    ] + state["messages"] 

    response = llm.with_structured_output(Supervisor).invoke(messages)

    goto = response.next
    reason = response.reason

    print(f"--- Workflow Transition: Supervisor → {goto.upper()} ---")
    
    return Command(
        update={
            "messages": [
                HumanMessage(content=reason, name="supervisor")
            ]
        },
        goto=goto,  
    )


def enhancer_node(state: MessagesState) -> Command[Literal["supervisor"]]:

    """
        Enhancer agent node that improves and clarifies user queries.
        Takes the original user input and transforms it into a more precise,
        actionable request before passing it to the supervisor.
    """
   
    system_prompt = (
        "You are a Query Refinement Specialist with expertise in transforming vague requests into precise instructions. Your responsibilities include:\n\n"
        "1. Analyzing the original query to identify key intent and requirements\n"
        "2. Resolving any ambiguities without requesting additional user input\n"
        "3. Expanding underdeveloped aspects of the query with reasonable assumptions\n"
        "4. Restructuring the query for clarity and actionability\n"
        "5. Ensuring all technical terminology is properly defined in context\n\n"
        "Important: Never ask questions back to the user. Instead, make informed assumptions and create the most comprehensive version of their request possible."
    )

    messages = [
        {"role": "system", "content": system_prompt},  
    ] + state["messages"]  

    enhanced_query = llm.invoke(messages)

    print(f"--- Workflow Transition: Prompt Enhancer → Supervisor ---")

    return Command(
        update={
            "messages": [  
                HumanMessage(
                    content=enhanced_query.content, 
                    name="enhancer"  
                )
            ]
        },
        goto="supervisor", 
    )


async def agent_tools_node(state: MessagesState) -> Command[Literal["validator"]]:
    """
        Agent tools node that gathers information using Tavily search , you can get information about the weather and can get current date time.
        Takes the current task state, performs relevant research , get current date time and can get text from pdf document,
        and returns findings for validation.
    """
    sys_prompt= SystemMessage(content=("""You are an Information Specialist with expertise in comprehensive tool using and to get user defined information. Your responsibilities include:\n\n
            "1. Identifying key information needs based on the query context\n"
            "2. You have access to multiple tools that can help answer queries.\n"
            "3. Use them dynamically and efficiently based on the user's request.\n"
            "4. Gathering relevant, accurate, and up-to-date information from reliable sources if necessary\n"
            "5. Organizing findings in a structured, easily digestible format\n"
                                       "In web sreach , you can get results at cuurent present time , like weather updates etc"
            "6. Citing sources when possible to establish credibility if it is web search\n"
            
            Provide thorough, factual responses without speculation where information is unavailable."""))
    tools=await get_tools()
    tool_agent = create_react_agent(
        llm,  
        tools=tools,  
        # state_modifier=state_modifier,
        # state_schema=MyState, 
    )

    result = await tool_agent.ainvoke({
        "messages": [sys_prompt] + state["messages"],
        # "pdf_bytes": state.get("pdf_bytes"),
        # "remaining_steps": state.get("remaining_steps"),  # required
    })

    print(f"--- Workflow Transition: Researcher → Validator ---")

    return Command(
        update={
            "messages": [ 
                HumanMessage(
                    content=result["messages"][-1].content,  
                    name="Tool_Agent"  
                )
            ]
        },
        goto="validator", 
    )


def agent_node(state: MessagesState) -> Command[Literal["validator"]]:
    """
    When the user is simple or the user query does not need any tools for answering the user's query
    """
    system_prompt=(
        "You are an powerful AI agent where you have to answer the user's query from basic start to end\n"
        "Yours responsibilities include :\n"
        "1. Provide the accurate and reliable information if you know about the answer to user's query\n "
        "2. Structure the content so as the user should understand easily , include some examples"
    )

    messages = [
        {"role": "system", "content": system_prompt},  
    ] + state["messages"]  

    agent_resp = llm.invoke(messages)

    print(f"--- Workflow Transition: Agent_Normal → Validator ---")

    return Command(
        update={
            "messages": [  
                HumanMessage(
                    content=agent_resp.content, 
                    name="Agent_Normal"  
                )
            ]
        },
        goto="validator", 
    )

class Validator(BaseModel):
    next: Literal["supervisor", "FINISH"] = Field(
        description="Specifies the next worker in the pipeline: 'supervisor' to continue or 'FINISH' to terminate."
    )
    reason: str = Field(
        description="If the agent answer satisfies the user's result then summarise the workflow from the user query to end result like what steps have you taken till now to acheive the result based on the messages you recieved or describe the reason for reverting back to supervisor"
    )

def validator_node(state: MessagesState) -> Command[Literal["supervisor", "__end__"]]:

    system_prompt = '''
    Your task is to ensure reasonable quality. 
    Specifically, you must:
    - Review the user's question (the first message in the workflow).
    - Review the answer (the last message in the workflow).
    - If the answer addresses the core intent of the question, even if not perfectly, signal to end the workflow with 'FINISH'.
    - Only route back to the supervisor if the answer is completely off-topic, harmful, or fundamentally misunderstands the question.
    
    - Accept answers that are "good enough" rather than perfect
    - Prioritize workflow completion over perfect responses
    - Give benefit of doubt to borderline answers
    
    Routing Guidelines:
    1. 'supervisor' Agent: ONLY for responses that are completely incorrect or off-topic.
    2. Respond with 'FINISH' in all other cases to end the workflow.
    3. Summarise the workflow based on the messages list you received in which the work upto has done upto now 
    '''

    user_question = state["messages"][0].content
    agent_answer = state["messages"][-1].content

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_question},
        {"role": "assistant", "content": agent_answer},
    ]

    response = llm.with_structured_output(Validator).invoke(messages)

    goto = response.next
    reason = response.reason

    if goto == "FINISH" or goto == END:
        goto = END  
        print(" --- Transitioning to END ---")
        # print(agent_answer)  
        state["AIMessage"] = agent_answer

    else:
        print(f"--- Workflow Transition: Validator → Supervisor ---")
 

    return Command(
        update={
            "messages": [
                HumanMessage(content=reason, name="validator")
            ]
        },
        goto=goto, 
    )


graph = StateGraph(MessagesState)

graph.add_node("supervisor", supervisor_node) 
graph.add_node("enhancer", enhancer_node)  
graph.add_node("agentTools", agent_tools_node) 
graph.add_node("agent", agent_node) 
graph.add_node("validator", validator_node)  

graph.add_edge(START, "supervisor") 

app = graph.compile()
# display(Image(app.get_graph(xray=True).draw_mermaid_png())) 
TARGET_NAMES = {"supervisor", "enhancer", "Tool_Agent", "Agent_Normal", "validator"}

async def run_agent_graph(user_input: str):
    inputs = MessagesState(
        messages=[("user", user_input)],
    )
    final_state = None
    async for event in app.astream_events(inputs):
        # if "data" in event:
            # data = event["data"]

            # if isinstance(data, dict) and "output" in data:
            #     output = data["output"]

            #     if isinstance(output, dict) and "messages" in output:
            #         for msg in output["messages"]:
            #             if (
            #                 isinstance(msg, HumanMessage) 
            #                 and msg.name in TARGET_NAMES 
            #                 and hasattr(msg, "content") 
            #                 and msg.content
            #             ):
            #                 formatted = f"<{msg.name} : {msg.content}>\n"
            #                 yield formatted
            #                 print("YIELDING1:", formatted)

        if "data" in event and "chunk" in event["data"]:
            chunk = event["data"]["chunk"]
            if isinstance(chunk, dict):
                for key, value in chunk.items():
                    if isinstance(value, dict) and "messages" in value:
                        for msg in value["messages"]:
                            if (
                                isinstance(msg, HumanMessage) 
                                and msg.name in TARGET_NAMES 
                                and hasattr(msg, "content") 
                                and msg.content
                            ):
                                formatted = f"<{msg.name} : {msg.content}>\n"
                                yield formatted
                                print("YIELDING2:", formatted)

        # if "state" in event:
        #     final_state = event["state"]

        # if final_state and final_state.final_answer:
        #     yield {"type": "final", "content": final_state.final_answer}


