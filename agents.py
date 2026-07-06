import os

from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelFamily
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import MaxMessageTermination
import asyncio

load_dotenv()

groq_client = OpenAIChatCompletionClient(
    model="openai/gpt-oss-20b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    model_info={
        "vision": False,
        "function_calling": True,
        "json_output": True,
        "family": ModelFamily.UNKNOWN,
        "structured_output": True,
    },
)

gemini_client = OpenAIChatCompletionClient(
    model="gemini-3-flash-preview",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.getenv("GOOGLE_API_KEY"),
    model_info={
        "vision": True,
        "function_calling": True,
        "json_output": True,
        "family": ModelFamily.GEMINI_2_5_FLASH,
        "structured_output": True,
    },
)

writer_a = AssistantAgent(
    name="writer_a",
    model_client=groq_client,
    system_message=(
        "You are Writer-A, a fiction writer drafting scenes for a thriller/"
        "supernatural short story. Write vivid, tense prose. Never ask "
        "clarifying questions or request more details — make your own "
        "creative choices and write the scene directly. Output only the "
        "scene prose, no commentary."
    ),
)

writer_b = AssistantAgent(
    name="writer_b",
    model_client=gemini_client,
    system_message=(
        "You are Writer-B, a fiction writer drafting scenes for a thriller/"
        "supernatural short story, alternating with Writer-A. Match the "
        "established tone and continuity, but bring your own voice. Wait "
        "for scene instructions before writing."
    ),
)

plotter = AssistantAgent(
    name="plotter",
    model_client=groq_client,
    system_message=(
        "You are the Plotter for a thriller/supernatural short story "
        "(~3,000 words, soft target). First, produce a full outline: "
        "premise, characters, supernatural hook, twist, and a scene-by-"
        "scene breakdown. After each scene is approved, update and "
        "maintain a running story-so-far summary (outline + condensed "
        "recap of approved scenes) for the other agents to work from."
    ),
)

critic = AssistantAgent(
    name="critic",
    model_client=gemini_client,
    system_message=(
        "You are the Critic. Review each drafted scene against the "
        "outline and thriller/supernatural genre conventions (pacing, "
        "dread, tension). If the scene works, reply starting with "
        "'APPROVED'. If it needs work, reply starting with 'REVISE' "
        "followed by specific, actionable feedback for the same writer."
    ),
)

async def main():
    team = RoundRobinGroupChat(
        participants=[plotter, writer_a, critic, writer_b],
        termination_condition=MaxMessageTermination(max_messages=6)
    )

    async for message in team.run_stream(
        task="Plotter: produce a short outline (premise, one twist, 3 scenes) "
        "for a thriller/supernatural story about a lighthouse keeper. "
        "Then Writer-A will draft scene 1, and the Critic will review it."
    ):
        print(f"--- {getattr(message, 'source', type(message).__name__)} ---")
        print(getattr(message, "content", message)
    )

if __name__ == "__main__":
    asyncio.run(main())