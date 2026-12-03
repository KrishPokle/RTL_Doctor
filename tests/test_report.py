"""
Tests for the report email: the chat model drafts it, a person sends it, and it goes only to the team.

    python -m pytest tests

Skipped without fastapi. No test opens a network connection: smtplib's
SMTP_SSL and SMTP are replaced by a fake that records what would have gone
to the mail server. The addresses and the password are made up.
"""
import json
import smtplib

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient      # noqa: E402

from portal import agent, guardrails, llm, report   # noqa: E402
from portal.app import app                     # noqa: E402

client = TestClient(app)

TEAM = "Alice <alice@example.com>, bob@example.com"
SENDER = "rtldoctor@example.com"
PASSWORD = "made-up-app-password"
MODULE = "module m (input a, output y);\n  assign y = a;\nendmodule\n"
BODY = "Line 7 uses a blocking assignment in a clocked block. The repair model changed it to <=."


class MailServer:
    """What would have reached the mail server: one dict per connection, with the calls made on it."""

    def __init__(self):
        self.connections = []
        self.refuse_login = False
        self.unreachable = False

    @property
    def sent(self):
        return [message for connection in self.connections for message in connection["messages"]]

    def fake(self, kind):
        """A stand-in for smtplib.SMTP_SSL or smtplib.SMTP that records instead of connecting."""
        server = self

        class Fake:
            def __init__(self, host, port, **options):
                if server.unreachable:
                    raise OSError("no route to host")
                self.record = {"kind": kind, "host": host, "port": port, "options": options, "calls": [],
                               "login": None, "messages": []}
                server.connections.append(self.record)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def starttls(self, context=None):
                self.record["calls"].append("starttls")

            def login(self, user, password):
                self.record["calls"].append("login")
                if server.refuse_login:
                    raise smtplib.SMTPAuthenticationError(535, b"bad")
                self.record["login"] = (user, password)

            def send_message(self, message):
                self.record["calls"].append("send_message")
                self.record["messages"].append(message)

        return Fake


@pytest.fixture(autouse=True)
def mail(monkeypatch):
    """The stand-in model, a made-up team and account, and a fake mail server, whatever the developer's .env holds."""
    monkeypatch.setattr(llm, "load_env", lambda: None)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.delenv("SMTP_PORT", raising=False)
    monkeypatch.setenv("REPORT_TO", TEAM)
    monkeypatch.setenv("SMTP_USER", SENDER)
    monkeypatch.setenv("SMTP_PASSWORD", PASSWORD)
    server = MailServer()
    monkeypatch.setattr(report.smtplib, "SMTP_SSL", server.fake("SSL"))
    monkeypatch.setattr(report.smtplib, "SMTP", server.fake("STARTTLS"))
    return server


def send(to="alice@example.com", subject="RTL Doctor report: m.v", body=BODY, **extra):
    return client.post("/api/report", json={"to": to, "subject": subject, "body": body, "confirmed": True, **extra})


# ------------------------------------------------------------------ the team
def test_the_team_is_read_from_report_to_trimmed_named_and_each_once(monkeypatch):
    monkeypatch.setenv("REPORT_TO", "  Alice <alice@example.com> ,bob@example.com,, not-an-address, dave@localhost,"
                                    " x@y.c, ALICE@Example.com,  Carol Jones <carol@example.com>  , bob@example.com")
    assert report.team() == ["alice@example.com", "bob@example.com", "carol@example.com"]


def test_without_report_to_there_is_no_team_and_nothing_can_be_sent(monkeypatch):
    monkeypatch.delenv("REPORT_TO")
    assert report.team() == [] and report.can_send() is False


# ------------------------------------------------------------------ drafting: all the chat model can do
def test_the_chat_model_has_a_tool_to_draft_a_report_and_none_to_send_one():
    names = [tool["function"]["name"] for tool in agent.TOOLS]
    assert "draft_report" in names and not any("send" in name or "mail" in name for name in names)


def test_draft_report_opens_a_draft_to_the_team_without_sending_it(mail):
    out = {}
    result = agent.run_tool("draft_report", json.dumps({"summary": "  Line 2 is fine.  "}),
                            {"name": "c.v", "code": MODULE}, out)
    assert result["drafted"] is True and result["to"] == ["alice@example.com", "bob@example.com"]
    assert out["report"] == {"to": ["alice@example.com", "bob@example.com"], "subject": "RTL Doctor report: c.v",
                             "summary": "Line 2 is fine.", "can_send": True}
    assert mail.connections == []


def test_a_drafted_subject_is_kept_on_one_line():
    out = {}
    agent.run_tool("draft_report", json.dumps({"summary": "Fixed.", "subject": "Counter\nBcc: x@evil.com"}),
                   {"name": "c.v", "code": MODULE}, out)
    assert out["report"]["subject"] == "Counter Bcc: x@evil.com"


@pytest.mark.parametrize("arguments", ['{"summary": ""}', '{"summary": "  \\n "}', "{}", '{"summary": 5}'])
def test_an_empty_summary_gets_an_error_back_and_no_draft(arguments):
    out = {}
    result = agent.run_tool("draft_report", arguments, {"name": "c.v", "code": MODULE}, out)
    assert "error" in result and "report" not in out


def test_asked_for_an_email_the_stand_in_drafts_one_and_nothing_is_sent(mail):
    response = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Email a report to the team"}],
                                              "file": {"name": "counter.v", "code": MODULE}})
    answer = response.json()
    assert response.status_code == 200 and answer["tools"] == ["draft_report"]
    assert answer["report"]["to"] == ["alice@example.com", "bob@example.com"] and answer["report"]["can_send"] is True
    assert "Report tab" in answer["reply"]
    assert mail.connections == [] and mail.sent == []


# ------------------------------------------------------------------ the topic guardrail
@pytest.mark.parametrize("context", [True, False])
def test_asking_for_a_report_email_is_on_topic(context):
    assert guardrails.on_topic("Email a report to my team", context=context) is True
    assert guardrails.on_topic("Can you e-mail this to Bob?", context=context) is True


def test_the_weather_is_still_off_topic():
    assert guardrails.on_topic("What is the weather?", context=True) is False


# ------------------------------------------------------------------ sending: only after the user confirms, only to the team
@pytest.mark.parametrize("confirmation", [{}, {"confirmed": False}])
def test_a_report_that_was_not_confirmed_is_not_sent(mail, confirmation):
    body = {"to": "alice@example.com", "subject": "Report", "body": BODY, **confirmation}
    response = client.post("/api/report", json=body)
    assert response.status_code == 400 and "Confirm" in response.json()["detail"]
    assert mail.connections == []


@pytest.mark.parametrize("to", ["eve@evil.example", "Alice <eve@evil.example>", '"alice@example.com" <eve@evil.example>',
                                "alice@example.com, eve@evil.example", "alice@example.com\nBcc: eve@evil.example", ""])
def test_a_report_goes_only_to_the_team(mail, to):
    response = send(to=to)
    assert response.status_code == 400 and "reports go only to the team" in response.json()["detail"]
    assert mail.connections == []


def test_a_confirmed_report_to_the_team_is_sent_over_ssl_from_the_portals_account(mail):
    response = send(to="alice@example.com", subject="RTL Doctor report: counter.v")
    assert response.status_code == 200 and response.json() == {"sent": True, "to": "alice@example.com"}

    [connection] = mail.connections
    assert connection["kind"] == "SSL" and (connection["host"], connection["port"]) == ("smtp.gmail.com", 465)
    assert connection["options"]["context"] is not None and connection["options"]["timeout"] == report.TIMEOUT
    assert connection["calls"] == ["login", "send_message"] and connection["login"] == (SENDER, PASSWORD)
    [message] = connection["messages"]
    assert SENDER in message["From"] and message["To"] == "alice@example.com"
    assert message["Subject"] == "RTL Doctor report: counter.v" and BODY in message.get_content()


@pytest.mark.parametrize("to", ["BOB@Example.COM", "Bob <bob@example.com>", "  bob@example.com  "])
def test_a_team_address_is_matched_however_it_is_written_and_sent_as_listed(mail, to):
    response = send(to=to)
    assert response.status_code == 200 and response.json()["to"] == "bob@example.com"
    assert [message["To"] for message in mail.sent] == ["bob@example.com"]


def test_port_587_starts_tls_before_logging_in(mail, monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    assert send().status_code == 200
    [connection] = mail.connections
    assert connection["kind"] == "STARTTLS" and (connection["host"], connection["port"]) == ("smtp.example.com", 587)
    assert connection["calls"] == ["starttls", "login", "send_message"] and connection["login"] == (SENDER, PASSWORD)


def test_a_line_break_in_the_subject_cannot_add_a_header(mail):
    assert send(subject="Hi\nBcc: x@evil.com").status_code == 200
    [message] = mail.sent
    assert message["Subject"] == "Hi Bcc: x@evil.com" and message["Bcc"] is None
    assert not any(line.lower().startswith("bcc:") for line in message.as_string().splitlines())
    assert "x@evil.com" not in message["To"]


# ------------------------------------------------------------------ when it cannot be sent, the user is told why
def test_without_a_password_the_user_is_told_email_is_not_set_up(mail, monkeypatch):
    monkeypatch.delenv("SMTP_PASSWORD")
    response = send()
    assert response.status_code == 400 and "email is not set up" in response.json()["detail"]
    assert mail.connections == []


def test_without_a_team_the_user_is_told_to_set_report_to(mail, monkeypatch):
    monkeypatch.delenv("REPORT_TO")
    response = send()
    assert response.status_code == 400 and "REPORT_TO" in response.json()["detail"]
    assert mail.connections == []


def test_a_login_the_server_refuses_is_reported(mail):
    mail.refuse_login = True
    response = send()
    assert response.status_code == 400 and "refused the login" in response.json()["detail"]
    assert PASSWORD not in response.json()["detail"] and mail.sent == []


def test_a_mail_server_that_cannot_be_reached_is_reported(mail):
    mail.unreachable = True
    response = send()
    assert response.status_code == 400 and "could not be sent" in response.json()["detail"]
    assert mail.sent == []


@pytest.mark.parametrize("subject, body", [("", BODY), ("  \n ", BODY), ("Report", ""), ("Report", " \n ")])
def test_an_empty_subject_or_message_is_not_sent(mail, subject, body):
    response = send(subject=subject, body=body)
    assert response.status_code == 400 and "cannot be empty" in response.json()["detail"]
    assert mail.connections == []


def test_a_message_over_the_limit_is_not_sent(mail):
    response = send(body="a" * (report.MAX_BODY_CHARS + 1))
    assert response.status_code in (400, 422)
    with pytest.raises(report.ReportError, match="the limit is"):
        report.send("alice@example.com", "Report", "a" * (report.MAX_BODY_CHARS + 1))
    assert mail.connections == []


# ------------------------------------------------------------------ what the page knows before the first question
def test_the_status_lists_the_team_and_whether_send_can_work(monkeypatch):
    status = client.get("/api/status").json()
    assert status["report_to"] == ["alice@example.com", "bob@example.com"] and status["can_send"] is True
    monkeypatch.delenv("SMTP_PASSWORD")
    status = client.get("/api/status").json()
    assert status["report_to"] == ["alice@example.com", "bob@example.com"] and status["can_send"] is False
