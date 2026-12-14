"""Freeze public general retention holdouts and prepare prompt-only OPD inputs."""

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq

HF = "https://huggingface.co/datasets"
GITHUB = "https://raw.githubusercontent.com"
SEED = "neso-general-retention-v1"
HOLDOUT_SIZE = 30
TOKEN = re.compile(r"\w+", re.UNICODE)
BFCL = "berkeley-function-call-leaderboard/bfcl_eval/data"
BFCL_REV = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
TAU_REV = "59a200c6d575d595120f1cb70fea53cef0632f6b"
REDUX_REV = "372ea425445d51e1ba1188c56e5e893f8138621f"
API_BANK_REV = "12e8158b7628c168f07e8f31fbbe3445e99f44cf"
TRIVIA_REV = "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"
GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866"
SIMPLE_QA_SHA = "feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032"


@dataclass(frozen=True)
class Source:
    url: str
    group: str = ""
    sha256: str = ""


def hf(repo, rev, file, group=""):
    return Source(f"{HF}/{repo}/resolve/{rev}/{file}", group)


def github(repo, rev, file, group=""):
    return Source(f"{GITHUB}/{repo}/{rev}/{file}", group)


def bfcl(categories):
    return [github("ShishirPatil/gorilla", BFCL_REV, f"{BFCL}/BFCL_v4_{name}.json", name) for name in categories]


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_source(source, cache):
    path = cache / digest(source.url)
    if not path.exists():
        with urlopen(source.url, timeout=45) as response:  # noqa: S310 - pinned public HTTPS sources
            value = response.read()
        if source.sha256 and hashlib.sha256(value).hexdigest() != source.sha256:
            raise ValueError(f"Content digest changed for {source.url}")
        atomic_write(path, value)
    value = path.read_bytes()
    if source.sha256 and hashlib.sha256(value).hexdigest() != source.sha256:
        raise ValueError(f"Cached content digest changed for {source.url}")
    return value


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def parse(source, raw):
    if source.url.endswith(".parquet"):
        return pq.read_table(pa.BufferReader(raw)).to_pylist()
    if source.url.endswith(".arrow"):
        return pa.ipc.open_stream(pa.BufferReader(raw)).read_all().to_pylist()
    if source.url.endswith(".py"):
        # The original tau-bench release stores test scenarios in Python source.
        # Parse its task literals without importing or executing upstream code.
        tree = ast.parse(raw)
        tasks = sorted(
            (node for node in ast.walk(tree) if isinstance(node, ast.keyword) and node.arg == "instruction"),
            key=lambda node: node.lineno,
        )
        return [{"instruction": ast.literal_eval(node.value)} for node in tasks]
    text = raw.decode("utf-8-sig")
    if source.url.endswith(".csv"):
        return list(csv.DictReader(text.splitlines(keepends=True)))
    if (
        source.url.endswith(".jsonl")
        or source.group.startswith(("simple_", "multi_turn_"))
        or "/BFCL_v4_" in source.url
    ):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def benchmark_sources(cache):
    redux = read_source(
        Source(f"https://huggingface.co/api/datasets/edinburgh-dawg/mmlu-redux-2.0/tree/{REDUX_REV}?recursive=true"),
        cache,
    )
    redux_subjects = [entry["path"] for entry in json.loads(redux) if entry["path"].endswith(".arrow")]
    if len(redux_subjects) != 57:
        raise ValueError(f"Expected all 57 MMLU-Redux subjects, found {len(redux_subjects)}")
    return {
        "ifeval": [hf("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl")],
        "ifbench": [
            hf("allenai/IFBench_test", "ed7c12452594b7028b15807b86d3938150b663ae", "data/train-00000-of-00001.parquet")
        ],
        "multi_if": [hf("facebook/Multi-IF", "0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa", "multiIF_20241018.csv")],
        "followbench_en": [
            hf(
                "YuxinJiang/FollowBench",
                "03a0578946afb379ee8c0fa8061c9c65daa0f93a",
                f"data_en/{name}_constraints.json",
                name,
            )
            for name in ("content", "example", "format", "mixed", "situation", "style")
        ],
        "mmlu_redux_2": [
            hf("edinburgh-dawg/mmlu-redux-2.0", REDUX_REV, item, item.split("/")[0]) for item in sorted(redux_subjects)
        ],
        "triviaqa_unfiltered_validation": [
            hf("mandarjoshi/trivia_qa", TRIVIA_REV, "unfiltered.nocontext/validation-00000-of-00001.parquet")
        ],
        "mmlu_pro": [
            hf("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", "data/test-00000-of-00001.parquet")
        ],
        "simpleqa": [
            Source(
                "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv", sha256=SIMPLE_QA_SHA
            )
        ],
        "math_500": [hf("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test.jsonl")],
        "gsm8k_main": [hf("openai/gsm8k", GSM8K_REV, "main/test-00000-of-00001.parquet")],
        "svamp": [github("arkilpatel/SVAMP", "78e727689e1c1bebfc4be39c446898e8e10b0518", "SVAMP.json")],
        "aime_2026": [hf("math-ai/aime26", "79037aebdb6580008fb960d17cb21fd3099083e3", "aime2026.jsonl")],
        "bfcl_v4_non_live": bfcl(
            (
                "simple_python",
                "simple_java",
                "simple_javascript",
                "multiple",
                "parallel",
                "parallel_multiple",
                "irrelevance",
            )
        ),
        "bfcl_v4_multi_turn": bfcl(
            ("multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context")
        ),
        "api_bank": [
            hf("liminghao1630/API-Bank", API_BANK_REV, f"test-data/{filename}.json", level)
            for filename, level in (("level-1-api", "level_1"), ("level-2-api", "level_2"), ("level-3", "level_3"))
        ],
        "tau_bench_original": [
            github("sierra-research/tau-bench", TAU_REV, f"tau_bench/envs/{domain}/tasks_test.py", domain)
            for domain in ("retail", "airline")
        ],
    }


def user_text(turns):
    if isinstance(turns, list):
        return [text for item in turns for text in user_text(item)]
    if isinstance(turns, dict) and turns.get("role", turns.get("from")) == "user":
        return [turns.get("content", turns.get("value", ""))]
    return []


def evaluation_record(benchmark, source, index, row):
    group = source.group
    native_id = next(
        (str(row[key]) for key in ("id", "question_id", "key", "Id", "example_id") if row.get(key) is not None),
        str(index),
    )
    if benchmark == "aime_2026":
        group = "I" if int(native_id) <= 15 else "II"
    if benchmark == "followbench_en":
        if not 1 <= row["level"] <= 5:
            return None
        group = str(row["level"])
    if benchmark == "multi_if":
        group = row["language"]
        prompts = [row[f"turn_{turn}_prompt"] for turn in range(1, 4)]
    elif benchmark.startswith("bfcl_v4_"):
        prompts = user_text(row["question"])
    elif benchmark == "svamp":
        prompts = [f"{row['Body']} {row['Question']}"]
    elif benchmark == "api_bank":
        prompts = [row.get("requirement", row.get("input", ""))]
    else:
        prompts = [next((row[key] for key in ("prompt", "problem", "question", "instruction") if row.get(key)), "")]
    prompts = [value.strip() for value in prompts if isinstance(value, str) and value.strip()]
    if not prompts:
        return None
    return {
        "id": f"{benchmark}:{source.group or 'default'}:{index}:{native_id}",
        "native_id": native_id,
        "row_index": index,
        "group": group,
        "source": source.url,
        "prompts": prompts,
    }


def tokens(text):
    return TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


def shingles(words):
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


class PromptOverlap:
    def __init__(self, rows):
        self.exact = set()
        self.near = defaultdict(set)
        self.length = []
        for row in rows:
            for prompt in row["prompts"]:
                words = tokens(prompt)
                signature = " ".join(words)
                if signature in self.exact:
                    continue
                self.exact.add(signature)
                grams = shingles(words)
                if grams:
                    idx = len(self.length)
                    self.length.append(len(grams))
                    for gram in grams:
                        self.near[gram].add(idx)

    def match(self, prompt):
        words = tokens(prompt)
        if " ".join(words) in self.exact:
            return "exact"
        grams = shingles(words)
        matches = Counter(idx for gram in grams for idx in self.near.get(gram, ()))
        if any(5 * count >= 4 * (len(grams) + self.length[idx] - count) for idx, count in matches.items()):
            return "near"
        return None


def order(value):
    return digest(f"{SEED}\0{value}")


def freeze(benchmark, rows):
    if benchmark == "aime_2026":
        if len(rows) != HOLDOUT_SIZE or Counter(row["group"] for row in rows) != {"I": 15, "II": 15}:
            raise ValueError("Expected both unmodified 15-problem AIME 2026 forms")
        return rows
    groups = defaultdict(list)
    stratified = benchmark in {
        "followbench_en",
        "multi_if",
        "bfcl_v4_non_live",
        "bfcl_v4_multi_turn",
        "api_bank",
        "tau_bench_original",
    }
    for row in sorted(rows, key=lambda record: order(record["id"])):
        groups[row["group"] if stratified else ""].append(row)
    if sum(map(len, groups.values())) < HOLDOUT_SIZE:
        raise ValueError(f"Only {len(rows)} usable evaluation rows for {benchmark}")
    result = []
    seen = set()
    while len(result) < HOLDOUT_SIZE:
        for group in sorted(groups):
            while groups[group]:
                row = groups[group].pop()
                fingerprint = tuple(" ".join(tokens(prompt)) for prompt in row["prompts"])
                if fingerprint not in seen:
                    seen.add(fingerprint)
                    result.append(row)
                    break
            if len(result) == HOLDOUT_SIZE:
                break
        if all(not group for group in groups.values()) and len(result) < HOLDOUT_SIZE:
            raise ValueError(f"Only {len(result)} distinct evaluation inputs for {benchmark}")
    return result


def sample_train(capability, source, rows, overlap, seen, count, processor=None, max_prompt_tokens=None):
    eligible = []
    excluded = Counter()
    max_tokens = 0
    for idx in sorted(range(len(rows)), key=lambda value: order(f"{source.url}\0{value}")):
        row = rows[idx]
        name = next(
            (str(row[key]) for key in ("id", "question_id", "prompt_id") if row.get(key) is not None), str(idx)
        )
        tools = []
        if capability == "tool_use":
            prompts = user_text(row["conversations"][:1])
            tools = tool_signatures(row["system"])
            if not tools:
                excluded["unusable_tools"] += 1
                continue
        elif "messages" in row:
            prompts = user_text(row["messages"])
        else:
            prompts = [row.get("question", row.get("prompt", ""))]
        if len(prompts) != 1 or not isinstance(prompts[0], str) or not 8 <= len(prompts[0].strip()) <= 1500:
            excluded["unusable_prompt"] += 1
            continue
        prompt = prompts[0].strip()
        key = " ".join(tokens(prompt))
        reason = "training_duplicate" if key in seen else overlap.match(prompt)
        if reason:
            excluded[reason] += 1
            continue
        value = {
            "id": f"{capability}:{digest(source.url)[:12]}:{idx}:{name}",
            "capability": capability,
            "messages": [{"role": "user", "content": prompt}],
        }
        if tools:
            value["tools"] = tools
        if processor is not None:
            # Match the JSONL reader's key order when the template renders tool schemas.
            saved_value = json.loads(json.dumps(value, sort_keys=True))
            encoded = processor.apply_chat_template(
                saved_value["messages"],
                tools=saved_value.get("tools"),
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            length = encoded["input_ids"][0].numel()
            if not 0 < length <= max_prompt_tokens:
                excluded["outside_model_prompt_limit"] += 1
                continue
            max_tokens = max(max_tokens, length)
        seen.add(key)
        eligible.append(value)
        if len(eligible) == count:
            return eligible, dict(excluded), max_tokens
    raise ValueError(f"Selected only {len(eligible)} of {count} rows for {capability} from {source.url}")


def tool_signatures(system):
    marker = "in JSON format that you can invoke:"
    offset = system.find(marker)
    if offset < 0:
        return []
    try:
        tools, _ = json.JSONDecoder().raw_decode(system[offset + len(marker) :].lstrip())
    except json.JSONDecodeError:
        return []
    if not isinstance(tools, list) or not 1 <= len(tools) <= 10:
        return []
    result = []
    names = set()
    for tool in tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", tool["name"])[:64]
        params = tool["parameters"]
        if (
            not name
            or name in names
            or params.get("type") not in {"object", "dict"}
            or not isinstance(params.get("properties"), dict)
        ):
            return []
        params = {**params, "type": "object"}
        names.add(name)
        result.append(
            {"type": "function", "function": {"name": name, "description": tool["description"], "parameters": params}}
        )
    return result


def training_sources():
    return {
        "instruction": [
            hf(
                "HuggingFaceTB/smoltalk",
                "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa",
                "data/smol-constraints/train-00000-of-00001.parquet",
            )
        ],
        "knowledge": [
            hf(
                "google-research-datasets/nq_open",
                "5dd9790a83002ad084ddeb7c420dc716852c6f28",
                "nq_open/train-00000-of-00001.parquet",
            ),
            hf("mandarjoshi/trivia_qa", TRIVIA_REV, "unfiltered.nocontext/train-00000-of-00001.parquet"),
        ],
        "math": [
            hf(
                "allenai/tulu-3-sft-personas-math-grade-filtered",
                "d1d1fc91e23d9a608280f1e31d5d730bd5536608",
                "data/train-00000-of-00001.parquet",
            ),
            hf("openai/gsm8k", GSM8K_REV, "main/train-00000-of-00001.parquet"),
        ],
        "tool_use": [hf("Team-ACE/ToolACE", "6bda777c88d21e5a204703c1ee45597a8fa4f734", "data.json")],
    }


def prepare(output, count, pilot=None, max_prompt_tokens=None, cache=None):
    os.umask(0o077)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache = cache or output / "source-cache"
    cache.mkdir(mode=0o700, exist_ok=True)
    processor = None
    if max_prompt_tokens is not None:
        from neso_sft_data import load_processor  # noqa: PLC0415 - source audit can run without model dependencies

        processor = load_processor()
    benchmarks = benchmark_sources(cache)
    training = training_sources()
    all_sources = [
        source for definition in (benchmarks, training) for sources in definition.values() for source in sources
    ]
    with ThreadPoolExecutor(max_workers=8) as executor:
        for _ in executor.map(lambda source: read_source(source, cache), all_sources):
            pass
    universe = []
    frozen = {}
    for benchmark, sources in benchmarks.items():
        rows = [
            evaluation_record(benchmark, source, idx, row)
            for source in sources
            for idx, row in enumerate(parse(source, read_source(source, cache)))
        ]
        rows = [row for row in rows if row is not None]
        universe.extend(rows)
        frozen[benchmark] = {
            "eligible_rows": len(rows),
            "holdouts": [
                {
                    **{key: value for key, value in row.items() if key != "prompts"},
                    "prompt_sha256": [digest(prompt) for prompt in row["prompts"]],
                }
                for row in freeze(benchmark, rows)
            ],
        }
    holdout = (json.dumps({"seed": SEED, "benchmarks": frozen}, indent=2) + "\n").encode()
    if pilot is not None and holdout != (pilot / "holdout-manifest.json").read_bytes():
        raise ValueError("Expanded sampling must preserve the pilot's frozen evaluation manifest")
    overlap = PromptOverlap(universe)
    train_records = []
    train_receipt = {}
    seen = set()
    for capability, sources in training.items():
        sources_receipt = []
        for index, source in enumerate(sources):
            quota = count // len(sources) + int(index < count % len(sources))
            records, excluded, max_tokens = sample_train(
                capability,
                source,
                parse(source, read_source(source, cache)),
                overlap,
                seen,
                quota,
                processor=processor,
                max_prompt_tokens=max_prompt_tokens,
            )
            train_records.extend(records)
            audit = {"source": source.url, "selected": len(records), "rejected_before_quota": excluded}
            if processor is not None:
                audit["max_prompt_tokens"] = max_tokens
            sources_receipt.append(audit)
        train_receipt[capability] = sources_receipt
    train_records.sort(key=lambda row: order(row["id"]))
    if pilot is not None:
        pilot_records = [json.loads(line) for line in (pilot / "general-prompts.jsonl").read_text().splitlines()]
        by_id = {row["id"]: row for row in train_records}
        if any(by_id.get(row["id"]) != row for row in pilot_records):
            raise ValueError("Expanded sampling must preserve the existing pilot prompt records")
        pilot_ids = {row["id"] for row in pilot_records}
        if len(pilot_ids) != len(pilot_records):
            raise ValueError("Duplicate prompt ID in pilot data")
        train_records = pilot_records + [row for row in train_records if row["id"] not in pilot_ids]
    serialized = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in train_records)
    atomic_write(output / "holdout-manifest.json", holdout)
    atomic_write(output / "general-prompts.jsonl", serialized.encode())
    receipt = {
        "seed": SEED,
        "records": len(train_records),
        "sha256": digest(serialized),
        "benchmarks_screened": len(frozen),
        "evaluation_rows_screened": len(universe),
        "screen": "NFKC case-folded token equality and 5-token-shingle Jaccard >= 0.8 across available evaluation user turns",
        "training_sources": train_receipt,
    }
    atomic_write(output / "general-prompts-receipt.json", (json.dumps(receipt, indent=2) + "\n").encode())
    print(  # noqa: T201
        json.dumps(
            {
                "records": len(train_records),
                "holdouts": sum(len(item["holdouts"]) for item in frozen.values()),
                "output": str(output),
            }
        )
    )  # noqa: T201 - CLI result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count-per-capability", type=int, default=80)
    parser.add_argument("--pilot", type=Path, help="Keep this existing prompt pool as the prefix")
    parser.add_argument("--source-cache", type=Path, help="Reuse cached upstream source files")
    parser.add_argument("--max-prompt-tokens", type=int, help="Filter prompts using the pinned model's chat template")
    args = parser.parse_args()
    if args.count_per_capability < 75:
        parser.error("--count-per-capability must be at least 75")
    if args.max_prompt_tokens is not None and args.max_prompt_tokens < 1:
        parser.error("--max-prompt-tokens must be positive")
    prepare(args.output, args.count_per_capability, args.pilot, args.max_prompt_tokens, args.source_cache)


if __name__ == "__main__":
    main()
