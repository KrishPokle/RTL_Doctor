"""
The language model behind the chat.

Settings come from the environment, or from a `.env` file in the repo root:

    LLM_BASE_URL   an OpenAI-compatible API, up to and including /v1
    LLM_API_KEY    the key for it (never commit this)
    LLM_MODEL      the model name to ask for

Without LLM_BASE_URL the portal uses StandIn: a few fixed rules that pick the
tools from keywords in the question. It runs the portal end to end with no
model and no key, but it cannot explain anything.

Both speak the OpenAI chat format: complete(messages, tools) returns one
assistant message, with `tool_calls` when the model wants a tool run.
"""
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 60        # seconds for one model reply


class LLMError(Exception):
    """The model could not be reached or answered with an error."""


def load_env(path=ROOT / ".env"):
    """Read KEY=VALUE lines into the environment. Variables that are already set win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, eq, value = line.strip().partition("=")
        if eq and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def get_llm():
    """The configured model, or the stand-in when none is configured."""
    load_env()
    base = os.environ.get("LLM_BASE_URL", "").strip()
    if not base:
        return StandIn()
    return ChatAPI(base, os.environ.get("LLM_API_KEY", ""), os.environ.get("LLM_MODEL", ""))


class ChatAPI:
    """An OpenAI-compatible chat completions endpoint."""

    def __init__(self, base_url, api_key, model):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.name = api_key, model

    def complete(self, messages, tools):
        # stream=False: some gateways (TAMU AI) stream by default, and this reads one JSON reply
        body = {"model": self.name, "messages": messages, "stream": False}
        if tools:
            body["tools"] = tools
        # a User-Agent of our own: some gateways refuse urllib's default one with 403 Forbidden
        request = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {self.api_key}",
                                                  "User-Agent": "rtl-doctor-portal"})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                message = json.load(response)["choices"][0]["message"]
        except urllib.error.HTTPError as e:
            raise LLMError(f"the model API answered {e.code} {e.reason}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise LLMError(f"the model API could not be reached: {getattr(e, 'reason', e)}") from e
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise LLMError("the model API sent a reply the portal cannot read") from e
        return {"role": "assistant", "content": message.get("content") or "",
                "tool_calls": message.get("tool_calls") or []}


# ------------------------------------------------------------------ stand-in
# what the question has to mention for each tool
WANTS_FIX = re.compile(r"\b(fix|repair|patch|correct)", re.I)
WANTS_SCHEMATIC = re.compile(r"\b(schematic|visuali[sz]e|draw|diagram|gates?|netlist)\b", re.I)
WANTS_CHECK = re.compile(r"\b(bugs?|lint|check|detect|wrong|errors?|warnings?|review|problems?|issues?)\b", re.I)
# "email a report", "draft the report", "a report for the team"; not "reported" or "report back"
WANTS_REPORT = re.compile(r"\be-?mail\b|\b(?:send|draft|write)\b[^.?!]*\breports?\b|\breports?\b[^.?!]*\bteam\b", re.I)
WANTS_BLOCKS = re.compile(r"\b(blocks?|block[- ]level|rtl[- ]level)\b", re.I)

# the lint checks that point at a bug type the repair model knows
BUG_OF_CHECK = {"BLKSEQ": "blocking_in_seq", "CASEINCOMPLETE": "missing_default",
                "WIDTHTRUNC": "width_off_by_one", "WIDTHEXPAND": "width_off_by_one"}


def _call(name, **arguments):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"id": f"standin_{name}", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def _say(text):
    return {"role": "assistant", "content": text, "tool_calls": []}


def _sentence(text):
    return text if text.endswith((".", "!", "?")) else text + "."


class StandIn:
    """Picks tools by keyword and reports what they returned. No model, no network."""
    name = None

    def complete(self, messages, tools):
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        question = messages[last_user]["content"]
        results = {}                                    # tool name -> its result, for this question
        for m in messages[last_user + 1:]:
            if m["role"] == "tool":
                results[m["tool_call_id"].removeprefix("standin_")] = json.loads(m["content"])
        if not tools:
            return _say("Choose a Verilog file first. Then I can check it for bugs, draw its schematic or try a fix.")

        if WANTS_REPORT.search(question):
            if WANTS_CHECK.search(question):            # "check it and email a report": the checks go first
                for tool in ("detect_bugs", "lint_rtl"):
                    if tool not in results:
                        return _call(tool)
            if "draft_report" not in results:
                found = [text(results[tool]) for tool, text in (("detect_bugs", self._detect_text),
                                                                ("lint_rtl", self._lint_text)) if tool in results]
                return _call("draft_report", summary=" ".join(found) or "RTL Doctor checked this file. The results "
                                                                       "of each tool that ran are listed below.")
            return _say(self._report_text(results["draft_report"]))
        if WANTS_FIX.search(question):
            if "detect_bugs" not in results:
                return _call("detect_bugs")             # the detector says which bug type to repair
            if "repair_rtl" not in results:
                bug = self._detected_bug(results["detect_bugs"])
                if bug is None:                         # no verdict from the detector: ask the linter
                    if "lint_rtl" not in results:
                        return _call("lint_rtl")
                    lint = results["lint_rtl"]
                    bug = next((BUG_OF_CHECK[f["code"]] for f in lint.get("findings", [])
                                if f["code"] in BUG_OF_CHECK), None)
                    if bug is None:
                        return _say(self._detect_text(results["detect_bugs"]) + " " + self._lint_text(lint)
                                    + (" None of the findings points at a bug type the repair model knows, "
                                       "so I did not try a fix." if "error" not in lint else ""))
                return _call("repair_rtl", bug_type=bug)
            return _say(self._repair_text(results["repair_rtl"]))
        if WANTS_SCHEMATIC.search(question):
            if "render_schematic" not in results:
                return _call("render_schematic", level="rtl" if WANTS_BLOCKS.search(question) else "gate")
            return _say(self._schematic_text(results["render_schematic"]))
        if WANTS_CHECK.search(question):
            for tool in ("detect_bugs", "lint_rtl"):
                if tool not in results:
                    return _call(tool)
            return _say(self._detect_text(results["detect_bugs"]) + " " + self._lint_text(results["lint_rtl"]))
        return _say("No language model is connected, so I can only run the tools. "
                    "Ask me to check the file for bugs, draw the schematic, or fix a bug.")

    @staticmethod
    def _detected_bug(result):
        """The bug type the detector found, or None when it did not run or found the module clean."""
        return result["bug_type"] if result.get("ran") and result["label"] == "buggy" else None

    @staticmethod
    def _detect_text(result):
        if not result.get("ran"):
            return _sentence("The bug detector did not run: " + result.get("reason", "unknown reason"))
        sure = f"{result['confidence']:.0%} sure"
        if result["label"] == "clean":
            return f"The bug detector (CodeT5+) finds no bug ({sure})."
        return (f"The bug detector (CodeT5+) finds a {result['bug_type'].replace('_', ' ')} bug ({sure}). "
                "Its confidence for each bug type is charted in the Findings tab.")

    @staticmethod
    def _lint_text(result):
        if "error" in result:
            return _sentence(result["error"])
        total = result["total"]
        if not total:
            return "The linter found nothing wrong with this file."
        checks = {}                                     # check -> how many findings
        for f in result["findings"]:
            checks[f["code"] or "error"] = checks.get(f["code"] or "error", 0) + 1
        lines = sorted({f["line"] for f in result["findings"] if f["line"]})
        where = f" on line{'s' * (len(lines) != 1)} {', '.join(map(str, lines[:8]))}" if lines else ""
        if len(lines) > 8:
            where += " and others"
        return (f"The linter reports {total} finding{'s' * (total != 1)}{where}: "
                + ", ".join(f"{n} {check}" for check, n in checks.items()) + ". The Findings tab lists them.")

    @staticmethod
    def _schematic_text(result):
        if "error" in result:
            return _sentence(result["error"])
        if result["drawn"]:
            level = "gate by gate" if result["level"] == "gate" else "as blocks"
            return f"The schematic is drawn {level} in the Schematic tab."
        return f"I could not draw the schematic: {result['reason']}"

    @staticmethod
    def _report_text(result):
        if "error" in result:
            return _sentence(result["error"])
        return "The report email is drafted in the Report tab. Read it, then press Send to email it to the team."

    @staticmethod
    def _repair_text(result):
        if "error" in result:
            return _sentence(result["error"])
        if result["fixed"]:
            return (f"The repair model changed the file for a {result['bug_type']} bug, and the result still "
                    "compiles. The Repair tab shows the change.")
        return f"No fix: {result['reason']}"
