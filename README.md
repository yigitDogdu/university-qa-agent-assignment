# Northbridge University QA agent

A single Python program builds a fictional local university database, prepares 30 training and 20 test question/answer pairs, evaluates `Qwen/Qwen2.5-0.5B-Instruct`, fine-tunes LoRA parameters with REINFORCE, and evaluates the same test set again.

## Run

Use Python 3.10 or later. Install the dependencies in `requirements.txt`, then run from this directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python university_agent.py --student-id YOUR_STUDENT_ID
```

The first run downloads the Hugging Face model. Generation and training happen in the same Python process. The default is 100 optimizer updates; use `--updates 100` for the assignment run.

The student ID is used only as the database-generation seed. The public report and source do not contain the personal ID used for the recorded run. The seeded database contains exactly 10 faculty, 10 courses, and 5 research projects.

## Tool protocol and metrics

Each assistant turn must be exactly one JSON object:

```json
{"tool":"search","query":"machine learning"}
{"tool":"read_record","id":"course_01"}
{"final":"Computer Science"}
```

The agent may make at most four tool requests. Plain prose is accepted as a final-answer fallback and is not treated as a tool request. Malformed JSON objects, unknown tools, malformed arguments, and unknown record IDs count as both a tool call and an invalid request. Invalid-request percentage is `100 × invalid tool requests / all tool requests`; it is zero when no tool was requested. Average calls includes invalid calls. Answer accuracy uses case-insensitive normalized phrase matching against reference answers.

## REINFORCE

One training question is sampled per optimizer update, cycling through the 30 prepared questions. Episodes are generated without gradients. Then the program recomputes log probabilities for the assistant-generated response tokens only; question prompts and tool results are context and do not contribute to loss. The episode reward is `+1` if correct, `0` otherwise, minus `0.05` for every tool call (including invalid calls). The policy-gradient loss is `-(reward - moving_average_baseline) × sum(log probabilities)`. The baseline uses exponential decay 0.9. Only LoRA parameters are optimized and saved.

## Recorded results

| Metric | Before training | After training |
|---|---:|---:|
| Answer accuracy | 10% | 90% |
| Average tool calls | 1.00 | 2.15 |
| Invalid tool requests | 95.00% | 11.63% |

Both evaluations used the same 20 questions and greedy decoding. Training used 100 optimizer updates. The report includes one successful and one failed interaction and discusses the results.

## Artifacts

- `run/database.json`, `run/train_questions.json`, `run/test_questions.json`
- `run/metrics_before.json`, `run/before.jsonl`
- `run/training_log.jsonl`
- `run/metrics_after.json`, `run/after.jsonl`
- `run/adapter/adapter_config.json` and `adapter_model.safetensors`
- `run/report.pdf`

The tokenizer and base model are loaded from Hugging Face on first use and are not duplicated in this repository.

## Source and report

Repository: https://github.com/yigitDogdu/university-qa-agent-assignment
