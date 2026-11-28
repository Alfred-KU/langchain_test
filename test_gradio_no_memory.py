from dotenv import load_dotenv
import gradio as gr
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)


def chat(message, history):
    # 'history' is received but deliberately NOT used -> no memory.
    if isinstance(message, dict):
        question = message.get("content", "")
    else:
        question = message

    try:
        return llm.invoke(question).text
    except Exception as error:
        return f"API error: {error}"


if __name__ == "__main__":
    gr.ChatInterface(
        fn=chat,
        title="Chat WITHOUT Memory",
        description=(
            "Each message is sent to the AI alone. Try: "
            "'My name is John.' then ask 'What is my name?'"
        ),
    ).launch()
