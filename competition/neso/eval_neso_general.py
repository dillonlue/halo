"""Score the fixed Neso capability-retention cohort with local verifiers."""

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import string
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

from prepare_neso_opd_general import (
    BFCL,
    BFCL_REV,
    atomic_write,
    benchmark_sources,
    digest,
    evaluation_record,
    github,
    parse,
    read_source,
)

logger = logging.getLogger(__name__)
CONTEXT = 8_192
SEED = 42
GENERATE = {"temperature": 0.0, "seed": SEED, "max_tokens": 1024}
CAPABILITIES = {
    "ifeval": "instruction",
    "ifbench": "instruction",
    "multi_if": "instruction",
    "mmlu_redux_2": "knowledge",
    "mmlu_pro": "knowledge",
    "triviaqa_unfiltered_validation": "knowledge",
    "simpleqa": "knowledge",
    "math_500": "math",
    "gsm8k_main": "math",
    "svamp": "math",
    "aime_2026": "math",
    "bfcl_v4_non_live": "tool_use",
}
UNSUPPORTED = {
    "followbench_en": "Requires a separate judge that checks the requested constraints.",
    "bfcl_v4_multi_turn": "Requires the BFCL multi-turn environments and tool execution.",
    "api_bank": "Requires the API-Bank tooling and level-specific evaluators.",
    "tau_bench_original": "Requires the tau-bench simulator and an interactive user model.",
}
METRICS = {
    "ifeval": "strict prompt-level IFEval verifier",
    "ifbench": "loose prompt-level IFBench verifier",
    "multi_if": "strict official Multi-IF verifiers with all available turns passing",
    "mmlu_redux_2": "greedy option letter using corrected label when supplied",
    "mmlu_pro": "greedy option letter",
    "triviaqa_unfiltered_validation": "normalized short-answer exact match against aliases",
    "simpleqa": "normalized short-answer exact match proxy",
    "math_500": "final answer symbolic equivalence",
    "gsm8k_main": "final answer numerical equivalence",
    "svamp": "final answer numerical equivalence",
    "aime_2026": "final answer numerical equivalence",
    "bfcl_v4_non_live": "native tool names and arguments with BFCL answer alternatives, local proxy",
}


def read_cohort(manifest, cache):
    sources = benchmark_sources(cache)
    loaded = {}
    answers = {}
    rows = []
    for benchmark, capability in CAPABILITIES.items():
        for ref in manifest["benchmarks"][benchmark]["holdouts"]:
            source = next(source for source in sources[benchmark] if source.url == ref["source"])
            if source not in loaded:
                loaded[source] = parse(source, read_source(source, cache))
            row = loaded[source][ref["row_index"]]
            record = evaluation_record(benchmark, source, ref["row_index"], row)
            if ref["id"] != record["id"] or ref["prompt_sha256"] != [digest(prompt) for prompt in record["prompts"]]:
                raise ValueError(f"Frozen prompt mismatch for {ref['id']}")
            if benchmark == "bfcl_v4_non_live":
                group = ref["group"]
                if group not in answers:
                    answers[group] = {}
                    if group != "irrelevance":
                        path = f"{BFCL}/possible_answer/BFCL_v4_{group}.json"
                        source = github("ShishirPatil/gorilla", BFCL_REV, path, group)
                        answers[group] = {
                            item["id"]: item["ground_truth"] for item in parse(source, read_source(source, cache))
                        }
                row = {**row, "expected_calls": [] if group == "irrelevance" else answers[group][row["id"]]}
            rows.append({"id": ref["id"], "benchmark": benchmark, "capability": capability, "record": row})
    return rows


def input_for(item):
    benchmark = item["benchmark"]
    row = item["record"]
    tools = None
    if benchmark in {"ifeval", "ifbench"}:
        prompt = row["prompt"]
    elif benchmark == "multi_if":
        return [json.loads(row["turn_1_prompt"])], tools
    elif benchmark in {"mmlu_redux_2", "mmlu_pro"}:
        choices = row.get("choices", row.get("options"))
        letters = string.ascii_uppercase[: len(choices)]
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(letters, choices, strict=True))
        prompt = f"{row['question']}\n\n{options}\n\nAnswer with only the letter of the correct option."
    elif benchmark in {"triviaqa_unfiltered_validation", "simpleqa"}:
        prompt = f"{row.get('question', row.get('problem'))}\n\nReply with only the short answer."
    elif benchmark == "bfcl_v4_non_live":
        tools = []
        for tool in row["function"]:
            params = {**tool["parameters"], "type": "object"}
            tools.append({"type": "function", "function": {**tool, "parameters": params}})
        return [
            {
                "role": "system",
                "content": "Use the relevant tools for the requested task. If no tool is suitable, respond directly.",
            },
            *row["question"][0],
        ], tools
    else:
        question = (
            f"{row['Body']} {row['Question']}" if benchmark == "svamp" else row.get("problem", row.get("question"))
        )
        prompt = f"{question}\n\nShow your reasoning and put your final answer in \\boxed{{}}."
    return [{"role": "user", "content": prompt}], tools


def answer_text(response):
    return re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()


def normalize(response):
    lower = response.casefold().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(?:a|an|the)\b", " ", lower).split())


def if_score(row, response, loose):
    from ifbench.instructions_registry import INSTRUCTION_DICT  # noqa: PLC0415

    return instruction_score(row, response, loose, INSTRUCTION_DICT)


def instruction_score(row, response, loose, verifier_registry):
    lines = response.split("\n")
    candidates = [response]
    if loose:
        candidates += ["\n".join(lines[1:]), "\n".join(lines[:-1]), "\n".join(lines[1:-1])]
        candidates += [candidate.replace("*", "") for candidate in candidates]
    candidates = [candidate.strip() for candidate in candidates if candidate.strip()]
    for instruction, values in zip(row["instruction_id_list"], row["kwargs"], strict=True):
        random.seed(SEED)
        kwargs = {key: value for key, value in values.items() if value is not None}
        kwargs = {
            key: int(value) if isinstance(value, float) and value.is_integer() else value
            for key, value in kwargs.items()
        }
        checker = verifier_registry[instruction](instruction)
        checker.build_description(**kwargs)
        if "prompt" in (checker.get_instruction_args() or {}):
            checker.build_description(prompt=row["prompt"])
        if not any(checker.check_following(candidate) for candidate in candidates):
            return False
    return bool(candidates)


def multi_if_score(row, turn, response):
    from ifeval import INSTRUCTION_DICT  # noqa: PLC0415 - the pinned Meta Multi-IF verifier

    spec = {
        "prompt": json.loads(row[f"turn_{turn}_prompt"])["content"],
        "instruction_id_list": json.loads(row[f"turn_{turn}_instruction_id_list"]),
        "kwargs": [json.loads(value) for value in json.loads(row[f"turn_{turn}_kwargs"])],
    }
    return instruction_score(spec, answer_text(response), False, INSTRUCTION_DICT)


def native_calls(response):
    calls = []
    for call in response.split("[TOOL_CALLS]")[1:]:
        name, separator, payload = call.partition("[ARGS]")
        if not separator or not name.strip():
            raise ValueError("Malformed tool call")
        arguments = json.loads(payload)
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        calls.append((name.strip(), arguments))
    return calls


def same_argument(actual, permitted):
    if isinstance(actual, str) and isinstance(permitted, str):
        return actual.strip().casefold() == permitted.strip().casefold()
    if isinstance(actual, dict) and isinstance(permitted, dict):
        return actual.keys() == permitted.keys() and all(
            same_argument(value, permitted[key]) for key, value in actual.items()
        )
    if isinstance(actual, list) and isinstance(permitted, list):
        return len(actual) == len(permitted) and all(
            same_argument(a, b) for a, b in zip(actual, permitted, strict=True)
        )
    if isinstance(actual, bool) or isinstance(permitted, bool):
        return actual is permitted
    return actual == permitted


def tool_score(expected, response):
    try:
        calls = native_calls(response)
    except ValueError:
        return False
    if not expected:
        return bool(response) and not calls
    if len(calls) != len(expected):
        return False

    def matching(actual, remaining):
        if not actual:
            return not remaining
        name, args = actual[0]
        for index, expected_call in enumerate(remaining):
            allowed = expected_call.get(name)
            if allowed is None or not args.keys() <= allowed.keys():
                continue
            valid_arguments = all(
                any(same_argument(args.get(key, ""), item) for item in alternatives)
                for key, alternatives in allowed.items()
            )
            if valid_arguments and matching(actual[1:], remaining[:index] + remaining[index + 1 :]):
                return True
        return False

    return matching(calls, expected)


def score(item, completion):
    from math_verify import parse as parse_math  # noqa: PLC0415
    from math_verify import verify  # noqa: PLC0415

    benchmark = item["benchmark"]
    row = item["record"]
    response = answer_text(completion)
    if benchmark in {"ifeval", "ifbench"}:
        return if_score(row, response, loose=benchmark == "ifbench")
    if benchmark == "bfcl_v4_non_live":
        return tool_score(row["expected_calls"], response)
    if benchmark in {"mmlu_redux_2", "mmlu_pro"}:
        correct = row.get("correct_answer")
        if correct is None:
            correct = row.get("answer_index", row["answer"])
        letter = string.ascii_uppercase[int(correct)]
        prediction = re.fullmatch(r"(?:\*\*)?([A-Z])(?:[.)])?(?:\*\*)?", response)
        return prediction is not None and prediction.group(1) == letter
    if benchmark == "triviaqa_unfiltered_validation":
        answer = row["answer"]
        return normalize(response) in {normalize(name) for name in [answer["value"], *answer["aliases"]]}
    if benchmark == "simpleqa":
        return normalize(response) == normalize(row["answer"])
    expected = str(row.get("answer", row.get("Answer"))).rpartition("#### ")[2]
    target = parse_math(f"${expected}$", parsing_timeout=3)
    prediction = parse_math(response, parsing_timeout=3)
    return bool(target and prediction and verify(target, prediction, timeout_seconds=3))


def summary(rows):
    result = {"benchmarks": {}, "capabilities": {}}
    for field, key in (("benchmark", "benchmarks"), ("capability", "capabilities")):
        groups = defaultdict(list)
        for row in rows:
            groups[row[field]].append(row["correct"])
        for name, passed in groups.items():
            result[key][name] = {"correct": sum(passed), "total": len(passed), "accuracy": sum(passed) / len(passed)}
    return result


def paired(baseline, current):
    for key in ("cohort_sha256", "generation", "evaluator_sha256", "runtime_versions", "image_digest"):
        if baseline[key] != current[key]:
            raise ValueError(f"Base and current results disagree on {key}")
    base = {row["id"]: row for row in baseline["examples"]}
    if base.keys() != {row["id"] for row in current["examples"]}:
        raise ValueError("Base and current results disagree on evaluated sample IDs")
    pairs = defaultdict(list)
    for row in current["examples"]:
        before, after = base[row["id"]]["correct"], row["correct"]
        for name in (row["benchmark"], row["capability"], "overall"):
            pairs[name].append((before, after))
    result = {}
    for name, values in pairs.items():
        wins = sum(after and not before for before, after in values)
        losses = sum(before and not after for before, after in values)
        discordant = wins + losses
        p_value = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant)
        result[name] = {
            "base_correct": sum(before for before, _ in values),
            "checkpoint_correct": sum(after for _, after in values),
            "total": len(values),
            "change_percentage_points": 100 * (wins - losses) / len(values),
            "improved_examples": wins,
            "regressed_examples": losses,
            "mcnemar_exact_p": p_value,
        }
    return result


def generate(engine, processor, sampling, inputs):
    prompts = []
    for messages, tools in inputs:
        encoded = processor.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
        tokens = encoded["input_ids"][0].tolist()
        if len(tokens) + GENERATE["max_tokens"] > CONTEXT:
            raise ValueError(f"Evaluation prompt has {len(tokens)} tokens and exceeds the context budget")
        prompts.append({"prompt_token_ids": tokens})
    generations = engine.generate(prompts, sampling, use_tqdm=True)
    replies = []
    for generation in generations:
        output = generation.outputs[0]
        tokens = list(output.token_ids)
        if tokens and tokens[-1] == processor.tokenizer.eos_token_id:
            tokens.pop()
        response = processor.tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        replies.append(
            {"completion": response, "completion_tokens": len(tokens), "finish_reason": output.finish_reason}
        )
    if len(replies) != len(inputs):
        raise RuntimeError("vLLM returned an incomplete batch of evaluation outputs")
    return replies


def evaluate(args, rows, digest_value):
    from neso_sft_data import load_processor  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    processor = load_processor()
    engine = LLM(
        model=str(args.model),
        tokenizer_mode="hf",
        dtype="bfloat16",
        hf_token=False,
        gpu_memory_utilization=0.7,
        max_model_len=CONTEXT,
        max_num_seqs=32,
        limit_mm_per_prompt={"image": 0},
        enforce_eager=True,
        generation_config="vllm",
        skip_tokenizer_init=True,
    )
    sampling = SamplingParams(**GENERATE, stop_token_ids=[processor.tokenizer.eos_token_id], detokenize=False)
    inputs = [input_for(row) for row in rows]
    completions = generate(engine, processor, sampling, inputs)
    dialogues = {i: [completion] for i, completion in enumerate(completions) if rows[i]["benchmark"] == "multi_if"}
    for turn in (2, 3):
        active = {}
        for index, answers in dialogues.items():
            prompt = rows[index]["record"][f"turn_{turn}_prompt"]
            if prompt in ("None", ""):
                continue
            history = inputs[index][0]
            history.extend(({"role": "assistant", "content": answers[-1]["completion"]}, json.loads(prompt)))
            active[index] = (history, None)
        if active:
            replies = generate(engine, processor, sampling, list(active.values()))
            for index, reply in zip(active, replies, strict=True):
                dialogues[index].append(reply)
    examples = []
    for index, (row, completion) in enumerate(zip(rows, completions, strict=True)):
        entry = {key: row[key] for key in ("id", "benchmark", "capability")}
        if index in dialogues:
            turns = [
                {**reply, "correct": multi_if_score(row["record"], turn, reply["completion"])}
                for turn, reply in enumerate(dialogues[index], start=1)
            ]
            entry.update(turns=turns, correct=all(turn["correct"] for turn in turns))
        else:
            entry.update(**completion, correct=score(row, completion["completion"]))
        examples.append(entry)
    report = {
        "model": str(args.model.resolve()),
        "cohort_sha256": digest_value,
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runtime_versions": {
            package: version(package)
            for package in ("vllm", "torch", "transformers", "ifbench", "math-verify", "pythainlp")
        },
        "slurm": {key: os.environ.get(f"NESO_EVAL_{key.upper()}") for key in ("allocation", "step", "node")},
        "generation": GENERATE,
        "image_digest": os.environ.get("NESO_EVAL_IMAGE_DIGEST"),
        "metrics": METRICS,
        "pending_benchmarks": UNSUPPORTED,
        **summary(examples),
        "examples": examples,
    }
    if args.baseline:
        report["comparison_to_base"] = paired(json.loads(args.baseline.read_bytes()), report)
    atomic_write(args.output, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    logger.info("Wrote %s", args.output)


def main():
    sys.path.extend(filter(None, os.environ.get("NESO_GENERAL_DEPENDENCIES", "").split(os.pathsep)))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    manifest = args.manifest.read_bytes()
    rows = read_cohort(json.loads(manifest), args.source_cache)
    if args.prepare_only:
        for row in rows:
            input_for(row)
        logger.info("Verified %d frozen examples over %d benchmarks.", len(rows), len(CAPABILITIES))
        return
    if not args.model or not args.output:
        parser.error("--model and --output are required for generation")
    evaluate(args, rows, hashlib.sha256(manifest).hexdigest())


if __name__ == "__main__":
    main()
