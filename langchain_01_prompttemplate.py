"""
TEST 1 - PromptTemplate
=======================

Purpose:
    Check that LangChain is installed and that PromptTemplate works.

Run:
    python langchain_01_prompttemplate.py

Optional: also test a REAL model API call (this is test 2, but handy here):
    setx OPENAI_API_KEY "sk-your-key-here"     (once, in a new terminal)
    set RUN_MODEL_CHECK=1
    python langchain_01_prompttemplate.py

    Or in PowerShell:
    $env:OPENAI_API_KEY = "sk-your-key-here"
    $env:RUN_MODEL_CHECK = "1"
    python langchain_01_prompttemplate.py
"""

import os
from importlib.metadata import version, PackageNotFoundError

from langchain_core.prompts import PromptTemplate


def heading(text):
    print()
    print("=" * 60)
    print(text)
    print("=" * 60)


heading("1. Check installation")

for package in ("langchain", "langchain-core", "langchain-openai"):
    try:
        print(f"{package:16s} -> {version(package)}")
    except PackageNotFoundError:
        print(f"{package:16s} -> NOT INSTALLED")


heading("2. Build a PromptTemplate")

template_text = "You are {role}. Explain {topic} in {words} words or less."

prompt = PromptTemplate(
    input_variables=["role", "topic", "words"],
    template=template_text,
)

print("template       :", prompt.template)
print("input_variables:", prompt.input_variables)

values = {
    "role": "a patient teacher",
    "topic": "vector databases",
    "words": "30",
}

print()
print("--- prompt.format(...) ---")
print(prompt.format(**values))


heading("3. Use .invoke() (LCEL / LangChain 1.x style)")

prompt_value = prompt.invoke(values)
print(type(prompt_value).__name__)
print(prompt_value.to_string())


heading("4. Use .partial() to pre-fill variables")

teacher_prompt = prompt.partial(role="a patient teacher", words="30")
print("remaining inputs:", teacher_prompt.input_variables)
print()
print(teacher_prompt.format(topic="RAG"))


heading("5. Missing variable check (expected error)")

try:
    prompt.format(topic="LangGraph")
except KeyError as error:
    print("Got expected KeyError for missing inputs:", error)
else:
    print("No error raised - check your input_variables!")


heading("6. Optional real model API check")

if os.environ.get("RUN_MODEL_CHECK") != "1":
    print("SKIPPED.")
    print("To run it, set OPENAI_API_KEY and RUN_MODEL_CHECK=1, then rerun.")
else:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY is not set. Skipping model call.")
    else:
        try:
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                model="gpt-4o-mini",
                api_key=api_key,
                temperature=0,
                max_retries=0,
                request_timeout=30,
            )

            chain = prompt | llm
            response = chain.invoke(values)

            print("API call OK. Model reply:")
            print("-" * 60)
            print(response.content)
            print("-" * 60)
        except Exception as error:
            print("API call FAILED:")
            print(f"{type(error).__name__}: {error}")


heading("DONE - test 1 finished")
