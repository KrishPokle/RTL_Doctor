"""
The report email: the chat model drafts it, a person sends it.

The model's only email tool is `draft_report`: it writes a summary, and the
draft opens in the Report tab. Sending takes the user's click on Send and a
confirmation, and then goes through POST /api/report, which sends

- only to the team: the addresses in REPORT_TO, checked here on the server
- from the account in SMTP_USER, logging in with SMTP_PASSWORD

Settings come from the environment or `.env`, never from code:

    REPORT_TO=you@tamu.edu,teammate@tamu.edu
    SMTP_USER=the-sending-account@gmail.com
    SMTP_PASSWORD=...               a Gmail app password (Google account > Security > App passwords)
    SMTP_HOST=smtp.gmail.com        the default
    SMTP_PORT=465                   the default: SSL. 587 uses STARTTLS.

Without them the draft still opens; Send says what is missing.
"""
import os
import re
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import parseaddr

MAX_SUBJECT_CHARS = 150
MAX_BODY_CHARS = 20_000
MAX_SUMMARY_CHARS = 4_000
TIMEOUT = 20            # seconds for the mail server
_ADDRESS = re.compile(r"[^@\s,;<>]+@[^@\s,;<>]+\.[A-Za-z]{2,}")


class ReportError(Exception):
    """The report was not sent. The message says why, for the user."""


def team():
    """The addresses a report may go to (REPORT_TO), in order, each once."""
    found = []
    for part in os.environ.get("REPORT_TO", "").split(","):
        address = parseaddr(part.strip())[1]
        if _ADDRESS.fullmatch(address) and address.lower() not in (a.lower() for a in found):
            found.append(address)
    return found


def can_send():
    """Is everything set for Send to work?"""
    return bool(team() and os.environ.get("SMTP_USER") and os.environ.get("SMTP_PASSWORD"))


def clean_subject(subject):
    """One line: a line break in a header would let the text add headers of its own."""
    return re.sub(r"\s+", " ", subject or "").strip()[:MAX_SUBJECT_CHARS]


def draft(file_name, summary, subject=None):
    """What the Report tab opens with. The page adds the tool results it holds below the summary."""
    return {"to": team(), "subject": clean_subject(subject) or clean_subject(f"RTL Doctor report: {file_name}"),
            "summary": summary.strip()[:MAX_SUMMARY_CHARS], "can_send": can_send()}


def send(to, subject, body):
    """Send one report to one team member. Returns the address it went to; raises ReportError if it did not go."""
    allowed = {address.lower(): address for address in team()}
    if not allowed:
        raise ReportError("no team addresses are set: put REPORT_TO in .env")
    # one address and nothing else: a list or a header smuggled in is refused, whatever the Python version's parser does
    address = None if re.search(r"[,;\r\n\x00]", to) else allowed.get(parseaddr(to.strip())[1].lower())
    if address is None:
        raise ReportError("reports go only to the team: the addresses in REPORT_TO")
    user, password = os.environ.get("SMTP_USER", ""), os.environ.get("SMTP_PASSWORD", "")
    if not (user and password):
        raise ReportError("email is not set up: put SMTP_USER and SMTP_PASSWORD in .env")
    subject = clean_subject(subject)
    if not subject or not body.strip():
        raise ReportError("the subject and the message cannot be empty")
    if len(body) > MAX_BODY_CHARS:
        raise ReportError(f"the message is {len(body):,} characters; the limit is {MAX_BODY_CHARS:,}")

    message = EmailMessage()
    message["From"] = f"RTL Doctor <{user}>"
    message["To"] = address
    message["Subject"] = subject
    message.set_content(body)
    host = os.environ.get("SMTP_HOST") or "smtp.gmail.com"
    try:
        port = int(os.environ.get("SMTP_PORT") or 465)
    except ValueError:
        raise ReportError("SMTP_PORT must be a number, such as 465") from None
    context = ssl.create_default_context()
    try:
        if port == 587:
            with smtplib.SMTP(host, port, timeout=TIMEOUT) as smtp:
                smtp.starttls(context=context)
                smtp.login(user, password)
                smtp.send_message(message)
        else:
            with smtplib.SMTP_SSL(host, port, context=context, timeout=TIMEOUT) as smtp:
                smtp.login(user, password)
                smtp.send_message(message)
    except smtplib.SMTPAuthenticationError as e:
        raise ReportError("the mail server refused the login: check SMTP_USER and SMTP_PASSWORD "
                          "(for Gmail, an app password)") from e
    except (smtplib.SMTPException, OSError) as e:
        raise ReportError(f"the email could not be sent ({type(e).__name__}: {e})") from e
    return address
