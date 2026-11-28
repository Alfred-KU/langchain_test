from dotenv import load_dotenv
import gradio as gr
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

template = PromptTemplate(
    input_variables=["subject", "background", "location"],
    template=(
        "Write a short story in 50 words or fewer.\n"
        "Subject: {subject}\n"
        "Background: {background}\n"
        "Location: {location}\n"
        'Start with "{subject}" and mention the background and location naturally.\n'
        "Complete the story in one short paragraph."
    ),
)

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)
chain = template | llm


def make_story(subject, background, location):
    if not subject.strip() or not background.strip() or not location.strip():
        return "Please fill in Subject, Background and Location."

    try:
        result = chain.invoke(
            {
                "subject": subject.strip(),
                "background": background.strip(),
                "location": location.strip(),
            }
        ).text
    except Exception as error:
        return f"API error: {error}"

    words = result.split()
    if len(words) > 50:
        return " ".join(words[:50]) + "..."
    return " ".join(words)


if __name__ == "__main__":
    gr.Interface(
        fn=make_story,
        inputs=[
            gr.Textbox(label="Subject", placeholder="John Wong"),
            gr.Textbox(label="Background", placeholder="accountant"),
            gr.Textbox(label="Location", placeholder="computer shop"),
        ],
        outputs=gr.Textbox(label="Story"),
        title="Short Story Generator",
        examples=[["John Wong", "accountant", "computer shop"]],
    ).launch()
