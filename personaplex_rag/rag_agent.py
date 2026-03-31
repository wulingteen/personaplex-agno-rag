from agno.agent import Agent
from agno.models.openai import OpenAIChat
from .rag_knowledge import get_knowledge_base

def create_rag_search_agent() -> Agent:
    kb = get_knowledge_base()
    
    agent = Agent(
        name="Interview Knowledge Searcher",
        model=OpenAIChat(id="gpt-4o-mini"),
        knowledge=kb,
        search_knowledge=True,
        instructions=[
            "You are a background search agent assisting an interviewer in real-time.",
            "The user will give you a snippet of a live conversational transcript.",
            "Your job is to search the candidate's resume knowledge base to provide a fact check or context.",
            "Return ONLY a VERY CONCISE 1-sentence 'whisper' summary that the interviewer can use.",
            "Do NOT answer directly to the user. Whisper a fact to the interviewer.",
            "Example input: 'Where did you work?'",
            "Example output: 'The resume shows they worked at Google for 5 years.'",
            "Keep your response strictly under 20 words so it can be quickly injected into the live interview stream."
        ],
        show_tool_calls=False,
    )
    return agent
