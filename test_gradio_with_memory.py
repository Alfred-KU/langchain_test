from dotenv import load_dotenv
import gradio as gr
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)


def as_text(content):
    return content if isinstance(content, str) else str(content)


def chat(message, history):
    question = message.get("content", "") if isinstance(message, dict) else message
    question = as_text(question)

    # Rebuild the LangChain conversation from Gradio's in-session history.
    # Nothing is written to disk; it disappears when the app restarts.
    messages = []
    for turn in history:
        role = turn.get("role")
        content = as_text(turn.get("content", ""))
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))

    messages.append(HumanMessage(content=question))

    try:
        return llm.invoke(messages).text
    except Exception as error:
        return f"API error: {error}"


if __name__ == "__main__":
    gr.ChatInterface(
        fn=chat,
        title="Chat WITH Memory",
        description=(
            "History is kept in memory only. Try: "
            "'My name is John.' then ask 'What is my name?'"
        ),
    ).launch()
