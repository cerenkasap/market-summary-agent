from langchain_openai import ChatOpenAI
from .config import OPENAI_API_KEY, OPENAI_MODEL

def get_llm():
    """
    Returns a LangChain-compatible ChatOpenAI instance.
    Temperature kept low for more deterministic business output.
    """
    return ChatOpenAI(
        model=OPENAI_MODEL,
        api_key=OPENAI_API_KEY,
        temperature=0.2,
    )
