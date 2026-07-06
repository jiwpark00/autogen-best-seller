import chainlit as cl
from autogen_agentchat.base import TaskResult
from autogen_agentchat.messages import ModelClientStreamingChunkEvent

from agents import build_team

INITIAL_TASK = (
    "Plotter: produce a short outline (premise, one twist, 3 scenes) "
    "for a thriller/supernatural story about a lighthouse keeper. "
    "Then Writer-A will draft scene 1, and the Critic will review it."
)

async def stream_team(team, task):
    streaming_msg = None

    async for message in team.run_stream(task=task):
        if isinstance(message, TaskResult):
            continue

        if isinstance(message, ModelClientStreamingChunkEvent):
            if streaming_msg is None:
                streaming_msg = cl.Message(author=message.source, content="")
            await streaming_msg.stream_token(message.content)
            continue

        if streaming_msg is not None and getattr(message, "source", None) == streaming_msg.author:
            # The full message for the turn we were streaming has arrived — finalize it.
            await streaming_msg.send()
            streaming_msg = None
            continue

        content = getattr(message, "content", None)
        if content is None:
            continue
        await cl.Message(author=getattr(message, "source", "system"), content=str(content)).send()

@cl.set_starters
async def starters():
    return [
        cl.Starter(
            label="Start the story",
            message=INITIAL_TASK,
        )
    ]

@cl.on_chat_start
async def on_chat_start():
    team = build_team()
    cl.user_session.set("team", team)

@cl.on_message
async def on_message(message: cl.Message):
    team = cl.user_session.get("team")
    await stream_team(team, message.content)