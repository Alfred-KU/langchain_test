from dotenv import load_dotenv
import gradio as gr
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# The system message sets the AI's role; the human message is the user's question.
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are {role}. Always answer in character, "
            "in {language}, in 50 words or fewer.",
        ),
        ("human", "{question}"),
    ]
)

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)
chain = prompt | llm


def ask(role, question, language):
    if not role.strip() or not question.strip():
        return "Please fill in both Role and Question."

    try:
        result = chain.invoke(
            {
                "role": role.strip(),
                "question": question.strip(),
                "language": language,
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
        fn=ask,
        inputs=[
            gr.Textbox(label="Role", placeholder="a pirate"),
            gr.Textbox(label="Question", placeholder="What is the capital of France?"),
            gr.Dropdown(
                label="Language",
                choices=["Traditional Chinese", "English", "Japanese", "Korean"],
                value="English",
            ),
        ],
        outputs=gr.Textbox(label="Answer"),
        title="Role Play AI (System Message)",
        examples=[
            ["a pirate", "What is the capital of France?", "English"],
            ["a patient teacher", "Explain photosynthesis in one sentence.", "Traditional Chinese"],
        ],
    ).launch()
