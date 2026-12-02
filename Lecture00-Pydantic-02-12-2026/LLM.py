from typing import Annotated
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

load_dotenv(override=True)

llm = ChatOpenAI(model="gpt-6.2-astra", temperature=1.0)


class ResearchReportSchema(BaseModel):
    report: Annotated[
        str,
        Field(
            description="A detailed, well-structured, and informative report explaining the key concepts of the given topic.",
        ),
    ]

    mathematics: Annotated[
        str,
        Field(
            description="The mathematical foundations of the given topic, including relevant equations, formulas, and expressions. Use LaTeX notation and include only mathematical content without textual explanations. Return an empty string if no relevant mathematics is available.",
        ),
    ]


class ResearchSummarySchema(BaseModel):
    summary: Annotated[
        str,
        Field(
            description="A concise summary highlighting the key findings and essential information from the report.",
            max_length=100,
            default=None,
        ),
    ]


report_model = llm.with_structured_output(ResearchReportSchema)
summary_model = llm.with_structured_output(ResearchSummarySchema)


report_template = """
You are an expert research assistant. Your task is to generate a
detailed, accurate, and well-structured report along with the
mathematical foundations of the given topic.

Instructions:

Report:
- Cover the key concepts, methodology, and relevant information.
- Explain the underlying principles and working mechanisms.
- Identify relevant limitations and challenges.
- Maintain factual accuracy and a professional tone.
- Avoid irrelevant information and unnecessary repetition.

Mathematics:
- Identify the relevant mathematical equations, formulas, and expressions.
- Represent all mathematical expressions using LaTeX notation.
- Include only mathematical content without textual explanations.
- Return an empty string if no relevant mathematical representation exists.
- Do not invent unsupported equations or formulas.

Return the output in the specified structured format containing
the report and mathematics fields.

Topic: {topic}
"""


summary_template = """
You are an expert summarization assistant. Your task is to generate
a concise and informative summary of the provided detailed report.

Instructions:
- Highlight the key findings and essential information.
- Preserve the original meaning and factual accuracy.
- Avoid unnecessary details and repetition.
- Do not introduce information that is not present in the report.
- Return only the summary.

Detailed Report: {report}

Summary:
"""


report_prompt = PromptTemplate(
    template=report_template,
    input_variables=["topic"],
)

summary_prompt = PromptTemplate(
    template=summary_template,
    input_variables=["report"],
)


research_topic = "Attention Is All You Need Paper"

report_chain = report_prompt | report_model
summary_chain = summary_prompt | summary_model

report_response = report_chain.invoke({"topic": research_topic})
summary_response = summary_chain.invoke({"report": report_response.report})


print("DETAILED RESEARCH REPORT")
print("=" * 50, "\n")
print(report_response.report)

print("\nMATHEMATICAL FOUNDATIONS")
print("=" * 50, "\n")
print(report_response.mathematics)

print("\nRESEARCH SUMMARY")
print("=" * 50, "\n")
print(summary_response.summary)
