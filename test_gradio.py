from dotenv import load_dotenv
import gradio as gr
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)


def answer(question):
    if not question.strip():
        return "Please type a question."

    try:
        result = llm.invoke(f"Answer in 50 words or fewer: {question}").text
    except Exception as error:
        return f"API error: {error}"

    words = result.split()
    if len(words) > 50:
        return " ".join(words[:50]) + "..."
    return " ".join(words)


gr.Interface(
    fn=answer,
    inputs=gr.Textbox(label="Your question", lines=2),
    outputs=gr.Textbox(label="Answer"),
    title="Ask the AI",
).launch()
