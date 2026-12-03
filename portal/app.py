"""
The RTL Doctor portal: a chat on the left, a dashboard on the right.

    python -m portal.app            # then open http://127.0.0.1:8000
    python -m portal.app --port 9000

The chat model is set in `.env` (see portal/llm.py and .env.example). Without
one, a stand-in answers that can only run the tools.
"""
import argparse
from pathlib import Path
from typing import Literal

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from portal import agent, llm, report
from portal.guardrails import FILE_TYPES, MAX_FILE_BYTES, check_file, filter_injection
from portal.llm import LLMError, get_llm

MAX_MESSAGES = 40               # turns of conversation sent along with a question
MAX_MESSAGE_CHARS = 4000

app = FastAPI(title="RTL Doctor")
# only requests addressed to this machine: another web site cannot reach the API by rebinding its own name to it
HOSTS = [h.strip() for h in os.environ.get("PORTAL_HOSTS", "127.0.0.1,localhost,testserver").split(",") if h.strip()]
app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_MESSAGE_CHARS)


class SourceFile(BaseModel):
    name: str = Field(max_length=200)
    code: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=MAX_MESSAGES)
    file: SourceFile | None = None


class ReportRequest(BaseModel):
    to: str = Field(max_length=320)
    subject: str = Field(max_length=2 * report.MAX_SUBJECT_CHARS)
    body: str = Field(max_length=report.MAX_BODY_CHARS)
    confirmed: bool = False


@app.get("/api/status")
def status():
    """What the page needs to know before the first question."""
    return {"model": get_llm().name, "file_types": FILE_TYPES, "max_file_bytes": MAX_FILE_BYTES,
            "report_to": report.team(), "can_send": report.can_send()}


@app.post("/api/file")
def accept_file(file: SourceFile):
    """Check a file when it is chosen, so a refusal comes before the first question about it."""
    refused = check_file(file.name, file.code)
    if refused:
        raise HTTPException(400, refused)
    return {"filtered_lines": filter_injection(file.code)[1]}


@app.post("/api/chat")
def chat(request: ChatRequest):
    if request.messages[-1].role != "user":
        raise HTTPException(400, "The last message has to be the user's question.")
    if request.file:
        refused = check_file(request.file.name, request.file.code)
        if refused:
            raise HTTPException(400, refused)
    try:
        return agent.answer([m.model_dump() for m in request.messages],
                            request.file.model_dump() if request.file else None, get_llm())
    except LLMError as e:
        raise HTTPException(502, f"The language model did not answer: {e}.") from e


@app.post("/api/report")
def send_report(request: ReportRequest):
    """Send the report the user read and confirmed. The chat model has no way to call this."""
    if not request.confirmed:
        raise HTTPException(400, "Confirm the report before it is sent.")
    llm.load_env()                  # the email settings, from .env
    try:
        to = report.send(request.to, request.subject, request.body)
    except report.ReportError as e:
        raise HTTPException(400, f"The report was not sent: {e}.") from e
    return {"sent": True, "to": to}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="page")

if __name__ == "__main__":
    import uvicorn
    p = argparse.ArgumentParser(description="Run the RTL Doctor portal.")
    p.add_argument("--port", default=8000, type=int)
    uvicorn.run(app, host="127.0.0.1", port=p.parse_args().port)
