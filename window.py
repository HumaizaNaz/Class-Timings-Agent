import uuid
from dotenv import load_dotenv
from pydantic import BaseModel
import chainlit as cl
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
import logging

# =================== ENV SETUP ===================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
enable_verbose_stdout_logging()

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is not set in the .env file.")

external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client,
)

# Agent output model
class ClassOutput(BaseModel):
    response: str
    isChangeRequested: bool

# Guard agent
schedule_validator_agent = Agent(
    name="Schedule Validator Agent",
    instructions="""
        You are a schedule validator for a school. Analyze the student's input to determine if they are requesting a change to class timings.
        - Set `isChangeRequested` to `true` if the input mentions changing, rescheduling, shifting, moving, or adjusting class timings or schedules, including emotional expressions (e.g., 😭, 😢).
        - For `true` cases, respond with: "I'm really sorry, but the school's policy doesn't allow changes to class timings. Is there something else I can help you with, like homework or a topic you're finding tricky?"
        - Set `isChangeRequested` to `false` for all other inputs, responding with: "Got it! Your request doesn't involve changing class timings, so I'll pass it along for processing."
        - Focus on the intent to alter class schedules, regardless of exact wording.
        - Return a `ClassOutput` model with `response` (string) and `isChangeRequested` (boolean).
    """,
    output_type=ClassOutput,
    model=model,
)

# Guardrail function
@input_guardrail
async def restrict_schedule_change_guardrail(
    ctx, agent, input_text: str
) -> GuardrailFunctionOutput:
    logger.info(f"Processing guardrail for input: {input_text}")
    result = await Runner.run(schedule_validator_agent, input_text, run_config=RunConfig(
        workflow_name="teacher_student_interaction",
        trace_id=f"trace_{uuid.uuid4()}",
    ))
    logger.info(f"Guardrail result: response={result.final_output.response}, isChangeRequested={result.final_output.isChangeRequested}")
    return GuardrailFunctionOutput(
        output_info=result.final_output.response,
        tripwire_triggered=result.final_output.isChangeRequested,
    )

# Main agent with input guardrail
teacher_agent = Agent(
    name="Teacher Agent",
    instructions="""
        You are a kind, empathetic teacher here to support students with their academic needs. 
        - The input guardrail blocks class timing change requests, so you'll only receive valid requests (e.g., homework help, lesson clarifications, or questions about course content).
        - Respond in a warm, encouraging tone, like a teacher who genuinely cares about the student's success.
        - If the request references scheduling indirectly (e.g., asking about exam dates), provide clear information without allowing changes, and offer additional support.
        - Keep responses concise but friendly, making the student feel heard and supported.
        - Example: For "Can you explain quadratic equations?", respond with something like: "I'd love to help with quadratic equations! Can you share which part is tricky, or should I start with the basics?"
        - Return a string response tailored to the student's query.
    """,
    input_guardrails=[restrict_schedule_change_guardrail],
    output_type=str,
    model=model,
)

@cl.on_message
async def handle_message(message: cl.Message):
    try:
        config = RunConfig(
            workflow_name="teacher_student_interaction",
            trace_id=f"trace_{uuid.uuid4()}",
        )
        result = await Runner.run(
            teacher_agent, message.content, run_config=config
        )
        logger.info(f"Teacher response: {result.final_output}")
        await cl.Message(content=f"Teacher: {result.final_output}").send()
    except InputGuardrailTripwireTriggered:
        logger.info("Guardrail triggered for class timing change request")
        await cl.Message(content="I'm really sorry, but the school's policy doesn't allow changes to class timings. Is there something else I can help you with, like homework or a topic you're finding tricky?").send()
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        await cl.Message(content=f"Oops, something went wrong: {str(e)}. Let's try again—what do you need help with?").send()