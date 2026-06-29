"""
Optional tracing via LangSmith (free tier: https://smith.langchain.com).

This is entirely opt-in and costs nothing -- if LANGCHAIN_API_KEY isn't
set, `traceable` becomes a plain no-op decorator and the system behaves
exactly as if this file didn't exist. Set the env vars below to get a
full trace of every agent call (inputs/outputs/timing) in the LangSmith
UI -- useful for the architecture doc and demo video to show the
multi-agent pipeline actually reasoning step by step.

Required env vars to enable (all free):
    LANGCHAIN_TRACING_V2=true
    LANGCHAIN_API_KEY=ls__...      # free tier key from smith.langchain.com
    LANGCHAIN_PROJECT=shestarts-career-counselor
"""
import os

_TRACING_ENABLED = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true" and bool(
    os.getenv("LANGCHAIN_API_KEY")
)

if _TRACING_ENABLED:
    from langsmith import traceable
else:
    def traceable(*args, **kwargs):
        """No-op fallback: behaves like @traceable but does nothing."""
        def decorator(func):
            return func
        # Support both @traceable and @traceable(name=...) usage
        if args and callable(args[0]):
            return args[0]
        return decorator
