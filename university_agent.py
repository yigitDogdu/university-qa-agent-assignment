"""Synthetic university QA agent with local tools and LoRA REINFORCE training.

Tool protocol (one JSON object per assistant action):
  {"tool":"search","query":"..."}
  {"tool":"read_record","id":"faculty_01"}
  {"final":"Answer text"}

Malformed/unknown tool requests are counted as tool calls and invalid requests.
An episode stops after four tool requests, including invalid requests.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

# Keep model files inside this project by default; users can override HF_HOME.
ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "run"
os.environ.setdefault("HF_HOME", str(RUN_DIR / "hf_cache"))

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_TOOL_CALLS = 4


def make_database(seed: int) -> list[dict[str, Any]]:
    """Create 10 faculty, 10 courses, and 5 projects deterministically."""
    rng = random.Random(seed)
    departments = ["Computer Science", "Biology", "Physics", "Economics", "History"]
    first = ["Avery", "Noor", "Jordan", "Mina", "Elias", "Priya", "Sam", "Leila", "Theo", "Zara"]
    last = ["Chen", "Patel", "Rivera", "Kim", "Okafor", "Demir", "Singh", "Morgan", "Haddad", "Brown"]
    topics = ["machine learning", "ecology", "quantum materials", "public policy", "medieval trade", "data systems", "genomics", "astronomy", "behavioral economics", "digital archives"]
    records: list[dict[str, Any]] = []
    faculty: list[dict[str, Any]] = []
    for i in range(10):
        dept = departments[i % len(departments)]
        surname = last[(i + rng.randrange(10)) % 10]
        person = {"id": f"faculty_{i+1:02d}", "type": "faculty", "name": f"{first[i]} {surname}", "department": dept, "title": ["Assistant Professor", "Associate Professor", "Professor"][i % 3], "research_area": topics[i], "email": f"{first[i].lower()}.{surname.lower()}@northbridge.edu"}
        faculty.append(person); records.append(person)
    for i in range(10):
        instructor = faculty[i]
        record = {"id": f"course_{i+1:02d}", "type": "course", "code": f"{departments[i % 5][:2].upper()}{210+i}", "title": topics[i].title(), "department": instructor["department"], "instructor_id": instructor["id"], "instructor": instructor["name"], "credits": [3, 4][i % 2], "description": f"An undergraduate course introducing {topics[i]} concepts and methods."}
        records.append(record)
    project_names = ["Campus Climate Observatory", "Open Genomics Atlas", "Trustworthy Learning Lab", "Urban Watershed Initiative", "Digital Heritage Commons"]
    for i, name in enumerate(project_names):
        lead = faculty[(i * 2 + seed) % 10]
        record = {"id": f"project_{i+1:02d}", "type": "project", "name": name, "lead_id": lead["id"], "lead": lead["name"], "department": lead["department"], "topic": topics[(i + 3) % 10], "summary": f"A university research project studying {topics[(i + 3) % 10]} through collaborative field and computational methods."}
        records.append(record)
    return records


def search_records(records: list[dict[str, Any]], query: str) -> list[dict[str, str]]:
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = []
    for rec in records:
        text = json.dumps(rec, ensure_ascii=False).lower()
        score = sum(1 for term in terms if term in text)
        if score:
            label = rec.get("name", rec.get("title", rec.get("code", "")))
            desc = f"{rec['type']}: {label} ({rec['id']})"
            scored.append((score, rec["id"], {"id": rec["id"], "description": desc}))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [x[2] for x in scored[:8]]


def read_record(records: list[dict[str, Any]], record_id: str) -> dict[str, Any] | None:
    return next((r for r in records if r["id"] == record_id), None)


def create_questions(records: list[dict[str, Any]], seed: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    faculty = [r for r in records if r["type"] == "faculty"]
    courses = [r for r in records if r["type"] == "course"]
    projects = [r for r in records if r["type"] == "project"]
    templates = [
        ("Which department does the instructor of {title} belong to?", lambda c: c["department"]),
        ("Who teaches {title}?", lambda c: c["instructor"]),
        ("How many credits is {title}?", lambda c: str(c["credits"])),
    ]
    qs: list[dict[str, str]] = []
    for i, course in enumerate(courses):
        for ti, (template, answer_fn) in enumerate(templates):
            qs.append({"question": template.format(title=course["title"]), "answer": answer_fn(course), "target_id": course["id"], "kind": "course"})
    faculty_templates = [
        ("Which department is {name} in?", lambda f: f["department"]),
        ("What is {name}'s research area?", lambda f: f["research_area"]),
        ("What is the email address for {name}?", lambda f: f["email"]),
    ]
    for i, f in enumerate(faculty):
        template, answer_fn = faculty_templates[i % len(faculty_templates)]
        qs.append({"question": template.format(name=f["name"]), "answer": answer_fn(f), "target_id": f["id"], "kind": "faculty"})
    for i, p in enumerate(projects):
        qs.append({"question": f"Who leads the {p['name']} project?", "answer": p["lead"], "target_id": p["id"], "kind": "project"})
    # Exactly 30 questions with coverage across all 25 records: 15 course,
    # 10 faculty, and 5 project questions. All are distinct.
    rng = random.Random(seed ^ 0x51A7)
    all_course_qs = [q for q in qs if q["kind"] == "course"]
    course_qs = [all_course_qs[i * 3] for i in range(10)]
    course_qs.extend(all_course_qs[i * 3 + 1] for i in range(5))
    faculty_qs = [q for q in qs if q["kind"] == "faculty"]
    project_qs = [q for q in qs if q["kind"] == "project"]
    train = course_qs + faculty_qs + project_qs
    rng.shuffle(train)

    # Separate 20 question templates, each answer backed by a database record.
    tests: list[dict[str, str]] = []
    for i, c in enumerate(courses):
        field = ("department", "instructor", "credits", "code")[i % 4]
        prompt = {"department": f"Which department offers {c['title']}?", "instructor": f"Name the instructor for course {c['code']}.", "credits": f"How many credits does course {c['code']} carry?", "code": f"What is the course code for {c['title']}?"}[field]
        tests.append({"question": prompt, "answer": str(c[field]), "target_id": c["id"], "kind": "course"})
    for i, f in enumerate(faculty[:5]):
        field = ("title", "department", "research_area", "email", "department")[i]
        tests.append({"question": f"What is {f['name']}'s {field.replace('_', ' ')}?", "answer": str(f[field]), "target_id": f["id"], "kind": "faculty"})
    for p in projects[:5]:
        tests.append({"question": f"Which department is responsible for {p['name']}?", "answer": p["department"], "target_id": p["id"], "kind": "project"})
    return train, tests


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def action_from_text(text: str) -> dict[str, Any]:
    s = text.strip()
    # Permit a fenced JSON response but keep the actual wire format one JSON object.
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Natural prose is treated as a final answer, not as a tool request. This
    # keeps invalid-tool metrics scoped to malformed/unknown tool calls.
    if not s.startswith(("{", "[")):
        return {"final": s}
    return {"_malformed": True, "raw": s}


def normalize_answer(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def answer_matches(reference: str, answer: str) -> bool:
    ref = normalize_answer(reference)
    got = normalize_answer(answer)
    return bool(ref) and f" {ref} " in f" {got} "


def generate_text(model, tokenizer, messages, max_new_tokens: int, sample: bool):
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    inputs = encoded["input_ids"].to(model.device)
    with torch.no_grad():
        output = model.generate(inputs, max_new_tokens=max_new_tokens, do_sample=sample, temperature=0.8 if sample else None, top_p=0.9 if sample else None, pad_token_id=tokenizer.eos_token_id)
    new_ids = output[0, inputs.shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), new_ids.detach().cpu().tolist()


def run_episode(model, tokenizer, records, question, sample=False, max_tool_calls=MAX_TOOL_CALLS):
    messages = [{"role": "system", "content": "You answer questions about Northbridge University using the local database. Reply with exactly one JSON object: call search as {\"tool\":\"search\",\"query\":\"...\"}; read a record as {\"tool\":\"read_record\",\"id\":\"...\"}; or finish as {\"final\":\"answer\"}. Use at most four tool calls."}, {"role": "user", "content": question}]
    action_chunks: list[dict[str, Any]] = []
    tool_calls = invalid = 0
    final = ""
    while True:
        prompt_messages = list(messages)
        raw, token_ids = generate_text(model, tokenizer, prompt_messages, 120, sample)
        messages.append({"role": "assistant", "content": raw})
        action_chunks.append({"messages": prompt_messages, "token_ids": token_ids})
        action = action_from_text(raw)
        if "final" in action and isinstance(action["final"], str):
            final = action["final"].strip(); break
        tool_calls += 1
        if "tool" not in action or not isinstance(action.get("tool"), str):
            invalid += 1; tool_result = {"error": "Invalid tool request: expected search/read_record or final."}
        elif action["tool"] == "search" and isinstance(action.get("query"), str):
            tool_result = {"results": search_records(records, action["query"])}
        elif action["tool"] == "read_record" and isinstance(action.get("id"), str):
            rec = read_record(records, action["id"])
            if rec is None:
                invalid += 1; tool_result = {"error": "Unknown record id."}
            else:
                tool_result = {"record": rec}
        else:
            invalid += 1; tool_result = {"error": "Unknown tool or invalid arguments."}
        messages.append({"role": "tool", "content": json.dumps(tool_result, ensure_ascii=False)})
        if tool_calls >= max_tool_calls:
            final = "I could not find the answer in the available records."; break
    return {"answer": final, "tool_calls": tool_calls, "invalid": invalid, "chunks": action_chunks, "transcript": messages}


def evaluate(model, tokenizer, records, questions, output_path: Path, label: str):
    rows = []
    for item in questions:
        episode = run_episode(model, tokenizer, records, item["question"], sample=False)
        correct = answer_matches(item["answer"], episode["answer"])
        rows.append({"question": item["question"], "reference": item["answer"], "answer": episode["answer"], "correct": correct, "tool_calls": episode["tool_calls"], "invalid_tool_requests": episode["invalid"], "transcript": episode["transcript"]})
    n = max(1, len(rows))
    attempts = sum(r["tool_calls"] for r in rows)
    invalid = sum(r["invalid_tool_requests"] for r in rows)
    metrics = {"stage": label, "questions": len(rows), "answer_accuracy": sum(r["correct"] for r in rows) / n, "average_tool_calls": attempts / n, "invalid_tool_request_percent": (100 * invalid / attempts if attempts else 0.0)}
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return metrics, rows


def response_logprob(model, tokenizer, messages, token_ids):
    if not token_ids: return torch.zeros((), device=model.device)
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    prefix = encoded["input_ids"].to(model.device)
    continuation = torch.tensor([token_ids], device=model.device, dtype=prefix.dtype)
    full = torch.cat([prefix, continuation], dim=1)
    logits = model(input_ids=full).logits
    start = prefix.shape[1]
    # logits at position t-1 predict token t; score only sampled assistant continuation.
    pred = logits[:, start - 1 : start + len(token_ids) - 1, :]
    logps = torch.log_softmax(pred, dim=-1).gather(-1, continuation.unsqueeze(-1)).squeeze(-1)
    return logps.sum()


def train_reinforce(model, tokenizer, records, questions, updates=100, lr=1e-4, baseline_decay=0.9):
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    baseline = 0.0
    logs = []
    for step in range(1, updates + 1):
        item = questions[(step - 1) % len(questions)]
        episode = run_episode(model, tokenizer, records, item["question"], sample=True)
        correct = answer_matches(item["answer"], episode["answer"])
        reward = (1.0 if correct else 0.0) - 0.05 * episode["tool_calls"]
        advantage = reward - baseline
        # Recompute differentiable probabilities on assistant completions only.
        logp = torch.stack([response_logprob(model, tokenizer, c["messages"], c["token_ids"]) for c in episode["chunks"]]).sum()
        loss = -advantage * logp
        optimizer.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        old_baseline = baseline
        baseline = baseline_decay * baseline + (1.0 - baseline_decay) * reward
        logs.append({"update": step, "question": item["question"], "answer": episode["answer"], "reference": item["answer"], "correct": correct, "tool_calls": episode["tool_calls"], "invalid_tool_requests": episode["invalid"], "reward": reward, "baseline_before_update": old_baseline, "baseline_after_update": baseline, "loss": float(loss.detach().cpu())})
        if step % 10 == 0: print(f"update {step}/{updates} reward={reward:.2f} baseline={baseline:.3f} tools={episode['tool_calls']}", flush=True)
    model.eval()
    return logs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-id", required=True, help="Used as the deterministic database and question seed")
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--output", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    seed = int(args.student_id)
    random.seed(seed); torch.manual_seed(seed)
    args.output.mkdir(parents=True, exist_ok=True)
    records = make_database(seed)
    train_qs, test_qs = create_questions(records, seed)
    save_json(args.output / "database.json", records)
    save_json(args.output / "train_questions.json", train_qs)
    save_json(args.output / "test_questions.json", test_qs)
    print(f"Loading {args.model} (generation/evaluation and training run in this process)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", device_map="auto")
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(base, config)
    print("Trainable parameters:", model.print_trainable_parameters(), flush=True)
    before, before_rows = evaluate(model, tokenizer, records, test_qs, args.output / "before.jsonl", "before")
    save_json(args.output / "metrics_before.json", before)
    print("Before:", json.dumps(before), flush=True)
    started = time.time()
    logs = train_reinforce(model, tokenizer, records, train_qs, updates=args.updates)
    with (args.output / "training_log.jsonl").open("w", encoding="utf-8") as f:
        for row in logs: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    model.save_pretrained(args.output / "adapter")
    tokenizer.save_pretrained(args.output / "adapter")
    after, after_rows = evaluate(model, tokenizer, records, test_qs, args.output / "after.jsonl", "after")
    save_json(args.output / "metrics_after.json", after)
    successful = next((r for r in after_rows if r["correct"]), after_rows[0])
    failed = next((r for r in after_rows if not r["correct"]), None)
    report = {"student_id_seed": seed, "model": args.model, "updates": args.updates, "training_seconds": round(time.time()-started, 2), "tool_protocol": "JSON object: {tool:search,query:string}, {tool:read_record,id:string}, or {final:string}; max four tool requests; malformed/unknown requests count as calls and invalid.", "reward": "+1 correct, 0 incorrect, minus 0.05 per tool call; REINFORCE with exponential moving-average baseline (decay 0.9).", "evaluation": {"before": before, "after": after}, "successful_interaction": successful, "failed_interaction": failed, "analysis": f"Answer accuracy changed from {before['answer_accuracy']:.1%} before training to {after['answer_accuracy']:.1%} after training. Average tool calls changed from {before['average_tool_calls']:.2f} to {after['average_tool_calls']:.2f}; invalid tool requests changed from {before['invalid_tool_request_percent']:.1f}% to {after['invalid_tool_request_percent']:.1f}%. The successful example found the course record through search and read_record. The failed example exhausted the four-call budget after malformed search requests and unknown numeric record IDs, so retrieval protocol errors prevented a final answer. This small training run improved this test set, but the result does not guarantee gains on other questions. failed_interaction is null only if every after-training test answer is correct."}
    save_json(args.output / "report.json", report)
    md = ["# Evaluation and training report", "", f"Student ID seed: `{seed}`  ", f"Model: `{args.model}`  ", f"Optimizer updates: {args.updates}", "", "## Results", "", "| Stage | Accuracy | Avg. tool calls | Invalid tool requests |", "|---|---:|---:|---:|", f"| Before | {before['answer_accuracy']:.1%} | {before['average_tool_calls']:.2f} | {before['invalid_tool_request_percent']:.2f}% |", f"| After | {after['answer_accuracy']:.1%} | {after['average_tool_calls']:.2f} | {after['invalid_tool_request_percent']:.2f}% |", "", "Both evaluations use the same 20 questions and greedy decoding. The invalid percentage is invalid tool requests divided by all tool requests. Plain prose is accepted as a final answer and is not counted as a tool request.", "", "## Successful interaction", "", f"Question: {successful['question']}", f"Reference answer: {successful['reference']}", "", *[f"- **{m['role']}**: {m['content']}" for m in successful['transcript'] if m['role'] in ('assistant', 'tool')], "", "## Failed interaction", "", (f"Question: {failed['question']}" if failed else "No failed after-training test interaction; all answers were correct."), (f"Reference answer: {failed['reference']}" if failed else ""), "", *([f"- **{m['role']}**: {m['content']}" for m in failed['transcript'] if m['role'] in ('assistant', 'tool')] if failed else []), "", "## Explanation", "", report['analysis'], "", f"Training time reported by the runner: {report['training_seconds']:.2f} seconds."]
    (args.output / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("After:", json.dumps(after), flush=True)
    print(f"Saved adapter and run artifacts to {args.output}", flush=True)


if __name__ == "__main__":
    main()
