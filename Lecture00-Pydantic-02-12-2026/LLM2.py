from typing import Annotated, Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-6.2-astra", temperature=1.0)


class FeedbackSchema(BaseModel):
    sentiment: Annotated[
        Literal["positive", "negative", "neutral", "mixed"],
        Field(description="The overall sentiment expressed in the customer feedback"),
    ]
    rating: Annotated[
        float, Field(description="The numerical rating provided by the customer")
    ]
    summary: Annotated[
        str,
        Field(
            description="A concise summary highlighting the key points of the feedback"
        ),
    ]
    purchase_amount: Annotated[
        float,
        Field(
            description="The total purchase amount mentioned in the feedback",
            default=0.0,
        ),
    ]
    positive_feedback: Annotated[
        list[str],
        Field(
            description="Positive experiences, compliments, and aspects appreciated by the customer"
        ),
    ]
    issues: Annotated[
        list[dict],
        Field(
            description=(
                "A list of issues identified in the customer feedback. "
                "Each dictionary must contain exactly three keys: "
                "'category' (str), representing the type of issue; "
                "'severity' (str), one of low, medium, high, or critical; "
                "'description' (str), explaining the issue. "
                "Return an empty list if no issues are found."
            ),
            default=[],
        ),
    ]
    feature_requests: Annotated[
        list[str],
        Field(
            description="New features, enhancements, or improvements requested by the customer"
        ),
    ]
    requires_follow_up: Annotated[
        bool,
        Field(
            description="Whether the feedback requires further action or follow-up communication with the customer"
        ),
    ]


model = llm.with_structured_output(
    FeedbackSchema, method="function_calling", strict=False
)

feedback_template = """
You are an expert customer feedback analyst. Your task is to
analyze the provided customer feedback and extract meaningful,
structured information.

Extract the following information:
- Sentiment: positive, negative, neutral, or mixed.
- Rating: Customer rating on a scale of 1 to 5.
- Summary: A concise summary of the feedback.
- Purchase amount: The amount paid by the customer, if mentioned.
- Positive feedback: A list of aspects the customer appreciates.
- Issues: A list of problems, including their category,
  description, and severity (low, medium, high, or critical).
- Feature requests: A list of requested features or improvements.
- Requires follow-up: Whether the feedback requires further action.

Instructions:
- Extract only information supported by the customer feedback.
- Do not invent missing information.
- Return None for missing optional values.
- Return an empty list when no relevant items are found.
- Keep the summary within 300 characters.
- Set requires_follow_up to True if any issue has high or
  critical severity.
- Return the output in the specified structured format.

Customer Feedback:
{feedback}
"""

prompt = PromptTemplate(
    template=feedback_template,
    input_variables=["feedback"],
)

feedback = """
I purchased the premium subscription last week for $29.99.
The interface is beautiful and easy to navigate. However,
the application crashes frequently when uploading large
files. Customer support took three days to respond.
I would also love to see a dark mode in the next update.
Overall, I would rate the application 3 out of 5.
"""

response = model.invoke(prompt.invoke({"feedback": feedback}))

print(response)

print(response.model_dump_json(indent=4))
