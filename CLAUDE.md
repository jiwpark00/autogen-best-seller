# AutoGen Best Seller

A learning/demo project exploring multi-agent fiction generation with
Microsoft's AutoGen (AgentChat), producing short thriller/supernatural
stories. Distinct from the `crewai-groq-demo` project — different framework,
different agent/conversation model (GroupChat, not a config-driven
role/task pipeline).

## Concept

- Genre: thriller / supernatural
- Output: one story per run, ~3,000 words as a **soft target**, not a hard
  gate — length is allowed to vary based on how the outline plays out
- Story is generated **scene-by-scene** across GroupChat rounds, not as one
  single 3,000-word generation pass

## Architecture (planned — not yet implemented)

Four agents in a single AutoGen `GroupChat`:

- **Plotter** — generates the outline: premise, characters, supernatural
  hook, twist, and a scene-by-scene breakdown. Also maintains the running
  story summary (see Context management below).
- **Writer-A** — drafts scenes. LLM: Groq (specific model TBD).
- **Writer-B** — drafts scenes. LLM: Google Gemini (specific model TBD).
  Deliberately a different provider than Writer-A for voice contrast
  between scenes, not redundancy.
- **Critic** — reviews each drafted scene against the outline and genre
  conventions (pacing, dread/tension), then either approves it (advance to
  the next scene) or sends it back to the same writer for revision.

### Scene loop

1. Plotter produces the full outline once, up front.
2. Writers alternate by scene: A, B, A, B, ... (simple round-robin to start;
   revisit scene-type-based assignment — e.g. action vs. atmosphere — once
   the two writers' actual voice differences are observed in practice).
3. Critic reviews each scene as drafted; approve advances to the next scene,
   reject loops back to the same writer.
4. Terminates when every outlined scene is approved.

### Context management

No dedicated "compressor" agent. Instead, the Plotter maintains a running
story-so-far summary (outline + condensed recap of approved scenes), and
that summary — not the full conversation transcript — is what gets fed back
into each agent's context each round. Use AutoGen's model-context
primitives (buffered/summarizing context) for this rather than a visible
persona in the GroupChat.

## UI

[Chainlit](https://chainlit.io), not Streamlit. Chosen specifically because
this project's whole point is watching the GroupChat unfold scene-by-scene —
Chainlit's async/streaming chat model shows agent turns as they happen,
where Streamlit's rerun-the-whole-script execution model is a much more
awkward fit for a live multi-agent conversation. (`crewai-groq-demo` uses
Streamlit, but that project is single-shot request/response, not a live
multi-turn conversation — different shape, different tool.)

## Key design decisions and rationale

- **GroupChat over a linear pipeline**: more idiomatic to AutoGen, and a
  better fit now that word count is a soft target rather than a fixed
  requirement — a rigid pipeline was the right call only under a hard
  length constraint.
- **Two writers, two different LLM providers**: intentional creative
  contrast (Groq model vs. Gemini model), not fallback/redundancy.
- **Phased, scene-by-scene writing**: mirrors how human writers actually
  work, keeps each generation call bounded, and is what makes context
  compression tractable (summarize approved scenes, don't replay them).

## Not yet decided

- Specific Groq model for Writer-A and specific Gemini model for Writer-B
- Exact speaker-selection implementation (custom selector function vs.
  AutoGen's built-in auto-selection)
- Termination condition mechanics (approval keyword vs. structured signal)
- Deployment target
- API key management — will need `GROQ_API_KEY` and a Gemini API key
  (likely `GOOGLE_API_KEY` or `GEMINI_API_KEY`) in `.env`, not committed

## Testing

No automated test suite yet. Since real runs call live LLM APIs (Groq and
Gemini), avoid tests that hit them on every run. Verify manually after
changes by running a full scene loop end-to-end and confirming each agent
produced sensible output. If/when automated tests are added, prefer mocking
the LLM calls.
