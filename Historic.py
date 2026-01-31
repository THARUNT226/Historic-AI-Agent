from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents import create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain.agents import AgentExecutor

load_dotenv()

# Wikipedia tool
wiki_tool = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(
        top_k_results=1,
        doc_content_chars_max=2000
    )
)

# Groq LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

prompt = PromptTemplate.from_template(
    """You are a helpful historian.

You have access to the following tools:
{tools}

You may ONLY use these tools:
{tool_names}

Use the following format:

Question: {input}
Thought: think about what to do
Action: one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
Thought: I now know the final answer
Final Answer: a concise historical summary

Begin!

Question: {input}
{agent_scratchpad}"""
)


agent = create_react_agent(
    llm=llm,
    tools=[wiki_tool],
    prompt=prompt
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=[wiki_tool],
    verbose=True
)


def run_agent(question: str):
    return agent_executor.invoke({"input": question})["output"]

while True:
    query = input("\nSearch historical topic (or 'exit'): ")
    if query.lower() == "exit":
        break

    print("\n--- Historical Information ---\n")
    print(run_agent(f"Give me historical information about {query}"))

