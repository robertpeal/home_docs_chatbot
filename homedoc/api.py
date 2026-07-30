"""HTTP service exposing the HomeDoc pipeline.

Two surfaces:

  /v1/chat/completions  OpenAI-compatible, so off-the-shelf chat frontends
                        (Open WebUI, LibreChat, ...) can point straight at it.
                        Stateless - the client sends its own history.

  /api/*                Native endpoints returning structured sources and
                        follow-ups, for a custom frontend that wants to render
                        them as links and buttons rather than markdown.

Run with:  uvicorn homedoc.api:app --host 0.0.0.0 --port 8100
"""
import json
import os
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import core

MODEL_NAME = "homedoc"

# Optional shared secret. Unset means no auth - fine on a trusted LAN, but set
# it before exposing this beyond one, since it answers from personal documents.
API_KEY = os.getenv("HOMEDOC_API_KEY")

app = FastAPI(title="HomeDoc API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("HOMEDOC_CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


def require_auth(request: Request):
    if not API_KEY:
        return
    header = request.headers.get("authorization", "")
    token = header[7:] if header.lower().startswith("bearer ") else header
    if token != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# --- Schemas ---------------------------------------------------------------
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_NAME
    messages: list[ChatMessage]
    stream: bool = False


class AskRequest(BaseModel):
    question: str
    history: list[ChatMessage] = []
    session_id: int | None = None


# --- Helpers ---------------------------------------------------------------
def split_question(messages):
    """Take the trailing user message as the question, the rest as history."""
    if not messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "user":
            history = [m.model_dump() for m in messages[:i]]
            return messages[i].content, history
    raise HTTPException(status_code=400, detail="No user message found")


def format_sources(sources):
    """Render sources as trailing markdown, for clients with no structured slot."""
    if not sources:
        return ""
    links = "\n".join(f"- [{s['title']}]({s['url']})" for s in sources)
    return f"\n\n**Source:**\n{links}"


def sse(payload):
    return f"data: {json.dumps(payload)}\n\n"


def chunk_envelope(completion_id, created, delta, finish_reason=None):
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": MODEL_NAME,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


# --- OpenAI-compatible surface ---------------------------------------------
@app.get("/v1/models", dependencies=[Depends(require_auth)])
def list_models():
    return {
        "object": "list",
        "data": [{"id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "homedoc"}],
    }


@app.post("/v1/chat/completions", dependencies=[Depends(require_auth)])
def chat_completions(req: ChatCompletionRequest):
    question, history = split_question(req.messages)
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if not req.stream:
        result = core.ask(question, history)
        content = result["answer"] + format_sources(result["sources"])
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            # Token counts aren't tracked; clients tolerate zeros here.
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def event_stream():
        yield sse(chunk_envelope(completion_id, created, {"role": "assistant", "content": ""}))
        for event in core.ask_stream(question, history):
            if event["type"] == "token":
                yield sse(chunk_envelope(completion_id, created, {"content": event["text"]}))
            elif event["type"] == "done":
                trailer = format_sources(event["sources"])
                if trailer:
                    yield sse(chunk_envelope(completion_id, created, {"content": trailer}))
        yield sse(chunk_envelope(completion_id, created, {}, finish_reason="stop"))
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --- Native surface --------------------------------------------------------
@app.post("/api/ask", dependencies=[Depends(require_auth)])
def api_ask(req: AskRequest):
    """Blocking ask returning structured sources and follow-ups."""
    history = [m.model_dump() for m in req.history]
    result = core.ask(req.question, history)

    if req.session_id is not None:
        core.save_message(req.session_id, "user", req.question)
        core.save_message(
            req.session_id, "assistant", result["answer"], result["sources"], result["followups"]
        )

    return result


@app.post("/api/ask/stream", dependencies=[Depends(require_auth)])
def api_ask_stream(req: AskRequest):
    """Streaming ask. Emits the raw pipeline events as SSE, so a custom
    frontend gets tokens plus the structured sources/follow-ups at the end."""
    history = [m.model_dump() for m in req.history]

    def event_stream():
        for event in core.ask_stream(req.question, history):
            yield sse(event)
            if event["type"] == "done" and req.session_id is not None:
                core.save_message(req.session_id, "user", req.question)
                core.save_message(
                    req.session_id,
                    "assistant",
                    event["answer"],
                    event["sources"],
                    event["followups"],
                )
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/sessions", dependencies=[Depends(require_auth)])
def list_sessions():
    return core.get_sessions()


@app.post("/api/sessions", dependencies=[Depends(require_auth)])
def new_session():
    return {"id": core.create_session()}


@app.get("/api/sessions/{session_id}", dependencies=[Depends(require_auth)])
def session_messages(session_id: int):
    return core.get_messages(session_id)


@app.delete("/api/sessions/{session_id}", dependencies=[Depends(require_auth)])
def remove_session(session_id: int):
    core.delete_session(session_id)
    return {"deleted": session_id}


class TitleRequest(BaseModel):
    session_id: int
    question: str
    answer: str


@app.post("/api/sessions/title", dependencies=[Depends(require_auth)])
def set_session_title(req: TitleRequest):
    title = core.generate_chat_title(req.question, req.answer)
    core.update_session_title(req.session_id, title)
    return {"title": title}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "provider": core.provider,
        "pipeline": core.PIPELINE,
        "vectors": core.get_vector_db().index.ntotal,
        "chat_model": getattr(core.llm, "model", None),
        "chat_url": core.ollama_chat_url,
        "embed_url": core.ollama_embed_url,
    }


# --- Web UI ----------------------------------------------------------------
# Mounted last: a mount at "/" matches greedily, so declaring it above would
# shadow every route defined after it.
STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
