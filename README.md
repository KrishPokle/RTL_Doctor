# RTL Doctor

An agent that finds, explains, and repairs bugs in Verilog RTL designs, and draws them as gate-level schematics.

| Who | Part |
|---|---|
| Pranav Senthilkumar | Bug detection: fine-tuned CodeT5+ |
| Krish Pokle | Bug repair: fine-tuned deepseek-coder; tools and portal |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python make_dataset.py           # builds data/rtl_bugs.csv (a few minutes)
```

The dataset is **not** in the repo. `make_dataset.py` rebuilds it, and its fixed random seed gives everyone the same 3,000 rows.

Verilog tools (iverilog, Yosys, Verilator) come from the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build). On Ubuntu, `sudo apt install iverilog yosys verilator` covers the repair model and the linter. The schematic also needs [netlistsvg](https://github.com/nturley/netlistsvg): `npm install -g netlistsvg` (it runs on Node.js).

## Run the final submission

Everything runs on your own computer. Steps 1 to 4 once, then the notebook from top to bottom.

1. **Packages.** Python 3.11 or newer, then `pip install -r requirements.txt` (PyTorch first, with the command from [pytorch.org](https://pytorch.org)). The tools are not Python packages: Icarus Verilog, Yosys and Verilator from the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) (Ubuntu: `sudo apt install iverilog yosys verilator`), and netlistsvg with Node.js: `npm install -g netlistsvg`.
2. **Keys.** Copy `.env.example` to `.env` and fill it in. Never put a key in code, a notebook or a screenshot. Every setting can also be an environment variable; in Colab, add them under Secrets (the key icon) and the notebook reads them from there.

   | Setting | What it is |
   |---|---|
   | `LLM_BASE_URL`, `LLM_MODEL` | The chat model: `https://chat-api.tamu.ai/api` and `protected.Claude-Opus-5` |
   | `LLM_API_KEY` | Your TAMU AI API key |
   | `REPORT_TO` | The team's addresses, comma-separated: the only ones a report may go to |
   | `SMTP_USER`, `SMTP_PASSWORD` | The account that sends the report and its Gmail app password |

3. **Model weights.** Not in the repo (too big). Put the bug detector's `detector.pt` and `run_config.json` in `checkpoints/detect/`, and the repair adapter in `checkpoints/repair/`, or train them: `python -m detect.train`, `python -m repair.train`.
4. **Data and scores.** `python make_dataset.py`, then `python -m detect.evaluate` and `python -m repair.evaluate` (the repair evaluation takes a while on a CPU). The notebook reads their results from `outputs/`.
5. **The notebook.** Open `project_final.ipynb` from the repo root and run all cells. It ends by starting the portal at http://127.0.0.1:8000. The portal answers only requests addressed to `127.0.0.1` or `localhost`; to open it through another name, such as Colab's proxy, add that host name to `PORTAL_HOSTS` (comma-separated) in the environment. `python -m portal.app` starts it on its own, and `python -m portal.evaluate` runs the evaluation without the notebook.

To hand in the code as a .zip: `git archive --format=zip -o rtl_doctor.zip HEAD`. It holds only files in git, so no `.env`, data or weights.

## Files

| File | What it is |
|---|---|
| `make_dataset.py` | Pulls Verilog from [shailja/Verilog_GitHub](https://huggingface.co/datasets/shailja/Verilog_GitHub) and injects one bug per module |
| `rtl_dataset.ipynb` | Dataset overview: `df.head()`, bug-type plot, baseline |
| `splits.py` | The train / val / test split that both models use |
| `rtl_tools.py` | Icarus Verilog, Verilator, Yosys and netlistsvg wrappers: does a module compile, lint it, do two modules behave the same, draw it as a schematic |
| `repair/prompt.py` | What the repair model reads and writes |
| `repair/train.py` | LoRA fine-tune of deepseek-coder-1.3b-instruct |
| `repair/evaluate.py` | Fix rate on the test split, next to the baseline |
| `repair/model.py` | Loads the model and adapter; `repair_rtl(model, tok, code, bug_type)` |
| `detect/model.py` | Bug detector; `detect_bugs(model, tok, code)` |
| `detect/train.py` | Fine-tune of the CodeT5+ 220M encoder |
| `detect/evaluate.py` | Macro-F1 on the test split, next to two baselines |
| `portal/app.py` | The web portal: `python -m portal.app` |
| `portal/agent.py` | One chat turn: system prompt, the tools the model may call, the loop that runs them |
| `portal/llm.py` | The chat model: any OpenAI-compatible API, or a built-in stand-in |
| `portal/guardrails.py` | Input guardrails: which files are accepted, the prompt-injection filter, the topic check |
| `portal/report.py` | The report email: the draft, and sending it to the team after the user confirms |
| `portal/evaluate.py` | The agent's evaluation: our test questions, expected vs. actual, written to `outputs/agent_eval.csv` |
| `examples/` | The Verilog files the evaluation asks about: one bug each, one clean, one with a planted instruction, and a file that is not Verilog |
| `project_final.ipynb` | The final notebook: data, both models, the evaluation, guardrails, the report email, and the portal |
| `portal/static/` | The page: chat on the left, dashboard on the right |
| `tests/` | `python -m pytest tests` |
| `docs/Project_M1_Proposal.pdf` | The M1 project proposal: models, tools, portal, guardrails, Nov 20 targets |

## Dataset

One row = one Verilog module.

| Column | Meaning |
|---|---|
| `module` | Module name |
| `code` | The Verilog (buggy or clean) |
| `label` | `clean` or `buggy` |
| `bug_type` | `blocking_in_seq`, `missing_default`, `width_off_by_one`, `inverted_condition`, `reset_polarity`, `wrong_operator`, or `none` |
| `bug_line` | Line the bug is on (`-1` if clean) |
| `n_lines` | Length of the module |
| `original_code` | The correct version (the repair model's target) |

## Train / val / test split

`splits.py` puts each module in `train` (80%), `val` (10%) or `test` (10%) from a hash of its original code, so the split is identical on every machine and for both models.

```python
import pandas as pd
from splits import add_split

df = add_split(pd.read_csv("data/rtl_bugs.csv"))
test = df[df.split == "test"]
```

## Bug detector

The CodeT5+ 220M encoder, mean-pooled, with a linear head over 7 classes: the six bug types and `none` (clean). A module longer than 512 tokens is cut into overlapping windows; the window least sure the module is clean gives the answer, so a bug deep in a long module is still seen. In training, a long module is cut to the window that holds its bug line, so the label always matches what the model reads.

```bash
python -m detect.train                    # 3 epochs on the train split, keeps the best val macro-F1
python -m detect.evaluate                 # macro-F1 on the test split, next to the baselines
python -m detect.evaluate --no-model      # baselines only
```

```python
from detect.model import load_detector, detect_bugs
model, tok = load_detector()              # checkpoints/detect
detect_bugs(model, tok, code)             # {'label': 'buggy', 'bug_type': 'reset_polarity', 'confidence': 0.97, ...}
```

**Metric**: macro-F1 over the 7 classes, so each bug type counts the same. **Baselines**: always predict the most common class, and TF-IDF of character 3-5-grams with logistic regression.

### First run (Nov 13)

3 epochs on 2,394 train modules (encoder lr 3e-5, head lr 1e-3, batch 8, CPU, 267 minutes). Val macro-F1 by epoch: 0.504, 0.680, 0.726. Scored on the test split: 315 modules.

| model | macro-F1 | accuracy | clean/buggy F1 |
|---|---|---|---|
| majority class | 0.062 | 27.9% | 0.000 |
| TF-IDF + logistic regression | 0.621 | 61.3% | 0.868 |
| **CodeT5+ 220M** | **0.718** | **70.5%** | **0.896** |

| class | test modules | TF-IDF F1 | CodeT5+ F1 |
|---|---|---|---|
| none (clean) | 88 | 0.613 | 0.569 |
| blocking_in_seq | 46 | 0.548 | 0.685 |
| missing_default | 23 | 0.727 | 0.667 |
| width_off_by_one | 45 | 0.592 | 0.621 |
| inverted_condition | 38 | 0.612 | 0.875 |
| reset_polarity | 35 | 0.640 | 0.778 |
| wrong_operator | 40 | 0.619 | 0.828 |

- When the detector calls a module clean it is always right (precision 1.00), but it calls only 40% of the clean modules clean. The other 60% get a bug type, so it errs toward flagging. Part of this comes from taking the most suspicious window of a long module.
- Val macro-F1 was still rising at epoch 3, so more epochs may help.
- The per-type numbers are on 23 to 46 modules each.

## Repair model

deepseek-coder-1.3b-instruct with a LoRA adapter. It reads the buggy module and the bug type and writes one SEARCH/REPLACE block (the buggy lines, then the fixed lines), which `repair/prompt.py` applies to get the patched module. `--format module` makes it write the whole corrected module instead; that is about 15 times more text to generate per fix.

```bash
python -m repair.train                    # 3 epochs on the buggy rows of the train split
python -m repair.train --resume           # continue a run that was stopped
python -m repair.evaluate                 # fix rate on the test split, next to the baseline
python -m repair.evaluate --no-model      # baseline only
```

It trains on a GPU if there is one and on the CPU otherwise. Gradient checkpointing is on by default and the run below peaked at about 9 GB of RAM. `--no-save-memory` is slightly faster, but it reached 14 GB before the longest modules came up. `--max-minutes 100` stops cleanly with a checkpoint so the run can go on later with `--resume`.

A fix has to apply to the module, change it, and not break a module that compiled. `repair_rtl` tries the model's first answer; if that fails, it tries the answers of a 4-beam search in order, and returns `None` when none is usable.

**Fix rate** is the share of modules that, after the repair, compile with Icarus Verilog and that Yosys proves equivalent to the original. A module without a usable fix stays as it was. **Baseline**: return the buggy input unchanged.

Fix rate can only be measured on modules the tools can judge: the original has to compile on its own and be synthesizable with at least one output. About a third of the dataset qualifies. The rest include other files, use modules defined elsewhere, or are testbenches. For those, `evaluate.py` reports only `exact`: the patch has the same text as the original.

### First run (Nov 12)

One epoch on 1,657 train examples (`--epochs 1 --dropout 0`, LoRA rank 16, CPU, 199 minutes), scored on the test split: 227 buggy modules, 90 of them scorable.

| bug type | scorable | fix rate | baseline | exact (all modules) |
|---|---|---|---|---|
| blocking_in_seq | 18 | 94.4% | 100.0% | 84.8% of 46 |
| inverted_condition | 11 | 72.7% | 0.0% | 84.2% of 38 |
| missing_default | 15 | 60.0% | 60.0% | 4.3% of 23 |
| reset_polarity | 24 | 83.3% | 4.2% | 71.4% of 35 |
| width_off_by_one | 6 | 33.3% | 16.7% | 60.0% of 45 |
| wrong_operator | 16 | 68.8% | 12.5% | 57.5% of 40 |
| **all** | **90** | **74.4%** | **34.4%** | **64.8% of 227** |

- The baseline is high for `blocking_in_seq` and `missing_default` because Yosys compares synthesized hardware: `=` and `<=` usually synthesize to the same circuit, and so does a full `case` without its `default`. For these two, `exact` says more than fix rate.
- The model's first answer was usable for 213 of the 227 modules. The second try found a usable fix for 8 more, and 6 stay unchanged. Before the compile check and the second try were added, the same adapter scored 70.0%.
- When a module has several identical `always @(posedge clk or negedge rst)` lines and one is flipped, the model sometimes flips another one instead of the odd one out.
- The per-type numbers are on 6 to 24 modules each, so they move a lot from one module.

## Portal

```bash
python -m portal.app        # then open http://127.0.0.1:8000
```

Choose a `.v` or `.sv` file (up to 100 kB) and ask about it. The chat runs the tools and the dashboard shows what they return:

| Question | Tool | Dashboard tab |
|---|---|---|
| Can you detect any bugs in my design? | `detect_bugs` (the CodeT5+ detector) and `lint_rtl` (Verilator) | Findings: the detector's confidence for each bug type, flagged source lines, findings by check |
| Can you visualize it as a gate-level schematic? | `render_schematic` | Schematic |
| Can you fix the bug? | `repair_rtl` | Repair: the change, with buttons to use or download the repaired file |
| Email a report to the team | `draft_report` | Report: the draft, which the user edits, sends and confirms |

**The chat model.** Copy `.env.example` to `.env` and set `LLM_BASE_URL` (an OpenAI-compatible API, up to and including `/v1`), `LLM_API_KEY` and `LLM_MODEL`. The model must support tool calling. With no `LLM_BASE_URL` a stand-in answers: it picks the tools from keywords in the question and reports what they returned, so the portal runs end to end without a key, but it cannot explain anything.

**The bug detector** is loaded on the first bug check. It needs PyTorch and the weights in `checkpoints/detect/` (`detector.pt` and `run_config.json`, written by `python -m detect.train`); without them the chat says so and the linter still runs.

**The repair model** is loaded on the first repair. It needs PyTorch and the adapter in `checkpoints/repair/`; without them the chat says so and the rest still works. On a CPU the first repair takes a few minutes.

The tools always run on the uploaded file: the model cannot pass them other code. The page keeps the conversation and the file; the server stores nothing.

### Guardrails

| Guardrail in the proposal | Where | What it does |
|---|---|---|
| Accept only `.v`/`.sv` files, size limit | `guardrails.check_file` | Refuses other types, files over 100 kB, non-text, and a file that names an absolute path (`` `include "/etc/passwd"``), since the tools would open it. |
| Refuse non-RTL questions | `guardrails.on_topic`, then the system prompt | A question passes if it uses hardware words, talks about the file, a bug or a fix, or is a short follow-up. Anything else is refused before the model sees it. |
| Prompt-injection filter | `guardrails.filter_injection` | Comments and strings that read like instructions to the assistant are replaced in the copy the chat model reads, and the page says which lines. The tools still run on the file as uploaded. |
| Sandbox and timeout on tool runs | `rtl_tools.py` | Every run gets a timeout and its own empty folder, eight folders deep, so a relative path (`../../x.v`) cannot leave it. This is not operating-system isolation: run the portal in a container if strangers can reach it. |
| Never show a fix that does not compile | `repair.prompt.usable_patch` | See Repair model. |
| User confirms before an email is sent | `portal/report.py`, `POST /api/report` | The chat model can only draft (`draft_report`). Sending takes Send, then "Yes, send it", and the server refuses a request that is not confirmed. |
| Reports go only to the team (course rule) | `report.send` | The server sends only to the addresses in `REPORT_TO`, whatever the page or the model asks for. |

The three input rules are fixed patterns, so rephrasing can get past them; the model's own instructions are the second layer. On the 3,000 dataset modules, `check_file` refuses 11 (all name an absolute path) and the injection filter flags none.

## Lint

`lint_rtl(code)` in `rtl_tools.py` runs Verilator's linter and returns a list of findings, each with `line`, `col`, `severity` (`warning` or `error`), `code` (Verilator's name for the check, such as `BLKSEQ`) and `message`. A clean module gives an empty list.

```bash
python rtl_tools.py design.v --lint
```

What it sees of the injected bugs, on 300 buggy modules from the dataset (counting only modules whose original lints without an error):

| bug type | bugs that add a lint finding | Verilator check |
|---|---|---|
| blocking_in_seq | 21 of 29 | `BLKSEQ`, `BLKANDNBLK` |
| missing_default | 17 of 26 | `CASEINCOMPLETE` |
| wrong_operator | 9 of 25 | `SELRANGE`, `WIDTHEXPAND` |
| width_off_by_one | 6 of 17 | `WIDTHTRUNC`, `WIDTHEXPAND` |
| inverted_condition | 1 of 29 | |
| reset_polarity | 0 of 36 | |

## Schematic

`render_schematic(code, level)` in `rtl_tools.py` has Yosys synthesize the module and netlistsvg draw it. It returns the SVG text, or `None` with the reason.

```bash
python rtl_tools.py design.v               # writes design.svg: single gates and flip-flops
python rtl_tools.py design.v --level rtl   # adders, comparators, multiplexers and registers as blocks
```

- A drawing is refused above 500 cells. Level `rtl` keeps buses and arithmetic as single blocks, so it still works for most designs that are too big to draw gate by gate.
- A module defined in another file is drawn as an empty box.
- Yosys gets 10 seconds and netlistsvg 30. Names from the Verilog are escaped before they go into the SVG.

## Rules

- Never commit API keys or passwords. Put them in `.env` (ignored by git).
- Never commit model weights. They go in `checkpoints/` (ignored).
- Both models are scored on the **same test split**: `split == "test"` from `splits.py`.
