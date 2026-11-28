from dotenv import load_dotenv
import gradio as gr
from langchain_core.output_parsers import SimpleJsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


@tool
def bmi_calculator(height_cm: float, weight_kg: float) -> str:
    """Calculate BMI from height in centimeters and weight in kilograms.
    Returns BMI value and whether the person is underweight, normal or overweight."""
    if height_cm <= 0 or weight_kg <= 0:
        return "Height and weight must be positive numbers."

    bmi = weight_kg / (height_cm / 100) ** 2
    if bmi < 18.5:
        category = "underweight"
    elif bmi < 25:
        category = "normal"
    else:
        category = "overweight"
    return f"BMI = {bmi:.1f} ({category})"


@tool
def metric_to_imperial(value: float, unit: str) -> str:
    """Convert a metric value to imperial units.
    Supports cm->inch, m->foot, km->mile, kg->pound, g->ounce, celsius->fahrenheit."""
    conversions = {
        "cm": ("inch", value / 2.54),
        "m": ("foot", value * 3.28084),
        "km": ("mile", value / 1.609344),
        "kg": ("pound", value * 2.20462),
        "g": ("ounce", value / 28.3495),
        "celsius": ("fahrenheit", value * 9 / 5 + 32),
    }
    key = unit.strip().lower()
    if key not in conversions:
        return f"Unsupported unit '{unit}'. Use cm, m, km, kg, g or celsius."
    target, converted = conversions[key]
    return f"{value} {unit} = {converted:.2f} {target}"


tools = {
    "bmi_calculator": bmi_calculator,
    "metric_to_imperial": metric_to_imperial,
}

tool_info = "\n".join(
    f"- {item.name}: {item.description} Args: {list(getattr(item, 'args', {}).keys())}"
    for item in tools.values()
)

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)

selector = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You choose which tool to use.\n"
            "Available tools:\n{tool_info}\n\n"
            'Return ONLY JSON: {{"tool": "tool_name" or "none", '
            '"reason": "why you chose it", "arguments": {{...}}}}\n'
            'If no tool fits, use "none" and explain briefly in "reason".',
        ),
        ("human", "{question}"),
    ]
).partial(tool_info=tool_info)

selector_chain = selector | llm | SimpleJsonOutputParser()


def ask(question):
    if not question.strip():
        return "Please enter a question."

    try:
        decision = selector_chain.invoke({"question": question})
    except Exception as error:
        return f"Selection error: {error}"

    tool_name = str(decision.get("tool", "none")).strip().lower()
    reason = decision.get("reason", "")
    arguments = decision.get("arguments", {})

    header = f"Tool chosen: {tool_name}\nReason: {reason}"

    if tool_name not in tools:
        return f"{header}\n\nI do not have such tools."

    try:
        result = tools[tool_name].invoke(arguments)
        return f"{header}\n\nResult: {result}"
    except Exception as error:
        return f"{header}\n\nTool error: {error}"


if __name__ == "__main__":
    gr.Interface(
        fn=ask,
        inputs=gr.Textbox(label="Question", lines=2),
        outputs=gr.Textbox(label="Answer", lines=8),
        title="LangChain Tools Demo",
        examples=[
            ["My height is 175 cm and my weight is 70 kg. Am I overweight?"],
            ["Convert 10 km to miles."],
            ["What is the capital of France?"],
        ],
    ).launch()
