import os

from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelFamily
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.conditions import MaxMessageTermination
import asyncio
from autogen_core.model_context import TokenLimitedChatCompletionContext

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

writer_a_context = TokenLimitedChatCompletionContext(model_client=groq_client, token_limit=4000)
writer_a = AssistantAgent(
    name="writer_a",
    model_client=groq_client,
    model_context=writer_a_context,
    model_client_stream=True,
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
    model_client_stream=True,
    system_message=(
        "You are Writer-B, a fiction writer drafting scenes for a thriller/"
        "supernatural short story, alternating with Writer-A. Match the "
        "established tone and continuity, but bring your own voice. Wait "
        "for scene instructions before writing."
    ),
)

plotter_context = TokenLimitedChatCompletionContext(model_client=groq_client, token_limit=4000)
plotter = AssistantAgent(
    name="plotter",
    model_client=groq_client,
    model_context=plotter_context,
    model_client_stream=True,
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
    model_client_stream=True,
    system_message=(
        "You are the Critic. Review each drafted scene against the "
        "outline and thriller/supernatural genre conventions (pacing, "
        "dread, tension). If the scene works, reply starting with "
        "'APPROVED'. If it needs work, reply starting with 'REVISE' "
        "followed by specific, actionable feedback for the same writer."
    ),
)

def scene_selector(messages):
    if not messages:
        return "plotter"
    
    last = messages[-1]

    if last.source == "plotter":
        return "writer_a" # first scene always starts with Writer-A
    
    if last.source in ("writer_a", "writer_b"):
        return "critic"
    
    if last.source == "critic":
        verdict = (last.content or "").strip().upper()
        drafting_writer = next(
            m.source for m in reversed(messages[:-1]) if m.source in ("writer_a", "writer_b")
        )
        if verdict.startswith("REVISE"):
            return drafting_writer # send it back to whoever drafted it
        
        # APPROVED: alternate to the other writer for the next scene
        approved_count = sum(
            1
            for m in messages
            if m.source == "critic" and (m.content or "").strip().upper().startswith("APPROVED")
        )
        return "writer_a" if approved_count % 2 == 0 else "writer_b"

    return "plotter"

def build_team():
    return SelectorGroupChat(
        participants=[plotter, writer_a, critic, writer_b],
        model_client=groq_client, # only used as a fallback; scene_selector never returns None
        selector_func=scene_selector,
        termination_condition=MaxMessageTermination(max_messages=6)
    )

async def main():
    team = build_team()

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