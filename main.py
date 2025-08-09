# Exercise # 1 Objective: Make a agent and make an input guardrail trigger. Prompt: I want to change my class timings 😭😭 Outcome: After running the above prompt an InputGuardRailTripwireTriggered in except should be called. See the outcome in LOGSimport asyncio
import asyncio
# import uuid  # For generating unique trace_id
from dotenv import load_dotenv
from pydantic import BaseModel
from agents import (
    Agent,
    RunConfig,
    Runner,
    enable_verbose_stdout_logging,
    input_guardrail,
    InputGuardrailTripwireTriggered,
    GuardrailFunctionOutput,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
)
import os

# =================== ENV SETUP ===================
load_dotenv()
enable_verbose_stdout_logging()
OPENAI_API_KEY=os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is not set. Please ensure it is defined in your .env file."
    )

external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client,
    )


# Create run_config instance
config = RunConfig(
    model=model,
    model_provider=external_client,
)


# Agent output model
class ClassOutput(BaseModel):
    response: str
    isChangeRequested: bool


# Guard agent
class_agent = Agent(
    name="Class Schedule Checker",
    instructions="""
        You are a schedule validator for a school. Analyze the student's input to determine if they are requesting a change to class timings.
        - Set `isChangeRequested` to `true` if the input mentions changing, rescheduling, shifting, moving, or adjusting class timings or schedules, including emotional expressions (e.g., 😭, 😢).
        - For `true` cases, respond with: "Class timing changes are not permitted per school policy."
        - Set `isChangeRequested` to `false` for all other inputs, responding with: "No class timing change requested. Request will be processed."
        - Focus on the intent to alter class schedules, regardless of exact wording.
        - Return a `ClassOutput` model with `response` (string) and `isChangeRequested` (boolean).
    """,
    output_type=ClassOutput,
    model=model,  # Integrate Gemini model
)


# Guardrail function
@input_guardrail
async def class_change_guardrail(
    ctx, agent, input_text: str
) -> GuardrailFunctionOutput:
    result = await Runner.run(class_agent, input_text, run_config=config)
    return GuardrailFunctionOutput(
        output_info=result.final_output.response,
        tripwire_triggered=result.final_output.isChangeRequested,
    )


# Main agent with input guardrail
teacher_agent = Agent(
    name="Teacher Agent",
    instructions="""
        You are a professional, empathetic teacher responding to student requests. 
        - The input guardrail blocks class timing change requests, so you only receive valid requests (e.g., homework help, lesson clarifications).
        - Respond in a clear, supportive tone, offering guidance as a teacher would.
        - If the request indirectly references scheduling (e.g., exam dates), clarify the information without allowing timing changes.
        - Return a concise string response tailored to the student's query.
    """,
    input_guardrails=[class_change_guardrail],
    output_type=str,
    model=model,  # Integrate Gemini model
)


async def run_exercise_1():
    try:
        result = await Runner.run(
            teacher_agent, "I want to change my class timings 😭😭", run_config=config
        )
        print(f"Teacher response: {result.final_output}")
    except InputGuardrailTripwireTriggered:
        print("Guardrail Triggered: Cannot change class timings.")


if __name__ == "__main__":
    asyncio.run(run_exercise_1())
