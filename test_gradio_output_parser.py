import json

from dotenv import load_dotenv
import gradio as gr
from langchain_core.output_parsers import (
    CommaSeparatedListOutputParser,
    JsonOutputParser,
    StrOutputParser,
)
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

prompt = PromptTemplate(
    input_variables=["input_text", "format_instruction"],
    template=(
        "Convert the student data below into the requested format.\n\n"
        "Data:\n{input_text}\n\n"
        "{format_instruction}\n\n"
        "Keep the same names and marks. Do not invent extra students."
    ),
)

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)

string_chain = prompt.partial(
    format_instruction=(
        "Output one plain English sentence summarizing the students. "
        "No lists, no CSV, no JSON."
    )
) | llm | StrOutputParser()

csv_chain = prompt.partial(
    format_instruction=(
        "Output ONLY a comma-separated list of items in the form Name:Mark, "
        "for example: John Wong:85, Mary Chan:92"
    )
) | llm | CommaSeparatedListOutputParser()

json_chain = prompt.partial(
    format_instruction=(
        'Output ONLY a valid JSON object like: '
        '{"students": [{"name": "John Wong", "mark": 85}]}'
    )
) | llm | JsonOutputParser()


def format_students(input_text, output_format):
    if not input_text.strip():
        return "Please enter at least one student."

    try:
        if output_format == "String Format":
            return string_chain.invoke({"input_text": input_text})

        if output_format == "CSV Format":
            items = csv_chain.invoke({"input_text": input_text})
            rows = ["name,mark"]
            for item in items:
                rows.append(item.replace(":", ",", 1).strip())
            return "\n".join(rows)

        result = json_chain.invoke({"input_text": input_text})
        return json.dumps(result, ensure_ascii=False, indent=2)
    except Exception as error:
        return f"Parser/API error: {error}"


if __name__ == "__main__":
    gr.Interface(
        fn=format_students,
        inputs=[
            gr.Textbox(
                label="Students (one per line: Name,Mark)",
                lines=5,
                placeholder="John Wong,85\nMary Chan,92\nAli,78",
            ),
            gr.Dropdown(
                label="Output format",
                choices=["String Format", "CSV Format", "JSON Format"],
                value="String Format",
            ),
        ],
        outputs=gr.Textbox(label="Formatted output", lines=8),
        title="Output Parser Demo",
        examples=[["John Wong,85\nMary Chan,92\nAli,78", "JSON Format"]],
    ).launch()
