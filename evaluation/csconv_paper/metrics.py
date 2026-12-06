"""Recompute the paper's automatic metrics from recorded predictions and untouched CSConv references."""
import argparse
from collections import Counter
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile


BERT_WEIGHTS = "3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3"
BLEURT_WEIGHTS = "8fc7075ba7877dfed58990f94fddc98069083df16bf324fbdd7e654bdc8d73bd"
BERT_REVISION = "8f23c25b06e129b6c986331a13d8d025a92cf0ea"
BLEURT_REVISION = "e22b9eb071dcb939da9fff08b20a7e746c72a830"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def aligned(data, predictions, mode, allow_partial):
    corpus = json.loads(data.read_text(encoding="utf-8"))
    expected = {}
    supporter_count = customer_count = 0
    for dialogue_id, dialogue in enumerate(corpus):
        sequence = dialogue["dialogue"]
        for index, turn in enumerate(sequence):
            if turn["speaker"] == "客户":
                customer_count += 1
                continue
            if turn["speaker"] != "客服":
                raise ValueError(f"Unexpected speaker at {(dialogue_id, index)}")
            supporter_count += 1
            if mode == "paper" or (index > 0 and sequence[index - 1]["speaker"] == "客户"):
                expected[dialogue_id, index] = turn

    seen = set()
    examples = []
    opener = gzip.open if predictions.suffix == ".gz" else open
    with opener(predictions, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            item = json.loads(line)
            key = (item["dialog_index"], item["turn_index"])
            if any(type(v) is not int for v in key) or key not in expected or key in seen:
                raise ValueError(f"Unknown, ineligible, or duplicate target on line {line_number}: {key}")
            seen.add(key)
            ref = expected[key]
            hypothesis = item["response"]
            if not isinstance(hypothesis, str):
                raise ValueError(f"Non-string response at {key}")
            prediction = item.get("strategy")
            if mode == "paper" and not (isinstance(prediction, str) or prediction is None):
                raise ValueError(f"Invalid strategy type at {key}")
            examples.append((key, ref["text"], hypothesis, ref["strategy"], prediction))
    if not examples or (not allow_partial and len(seen) != len(expected)):
        raise ValueError(f"Scoreable turns supplied {len(seen)} / expected {len(expected)}")
    examples.sort(key=lambda x: x[0])
    coverage = dict(dialogues_in_dataset=len(corpus), dialogues_with_scored_targets=len({d for d, _ in seen}),
                    customer_turns=customer_count, supporter_reference_turns=supporter_count,
                    eligible_targets=len(expected), scored_targets=len(examples), missing_eligible_targets=len(expected)-len(seen),
                    empty_responses=sum(not row[2].strip() for row in examples))
    if mode == "service":
        coverage.update(supporter_turns_without_preceding_customer=supporter_count-len(expected),
                        customer_turns_without_following_supporter=customer_count-len(expected))
    return examples, coverage


def rouge_l(reference, candidate):
    if not reference or not candidate:
        return 0
    # LCS over the same Chinese tokens used by corpus BLEU.
    dp = [0] * (len(candidate) + 1)
    for ref_token in reference:
        previous = 0
        for j, token in enumerate(candidate, 1):
            old = dp[j]
            dp[j] = previous + 1 if ref_token == token else max(dp[j-1], old)
            previous = old
    return 2 * dp[-1] / (len(reference) + len(candidate))


def lexical(examples):
    from sacrebleu.metrics import BLEU
    refs = [r for _, r, _, _, _ in examples]
    hyps = [c for _, _, c, _, _ in examples]
    values = {}
    for order in (2, 4):
        bleu = BLEU(tokenize="zh", lowercase=False, smooth_method="exp", effective_order=False, max_ngram_order=order)
        values[f"BLEU-{order}"] = bleu.corpus_score(hyps, [refs]).score
    values["ROUGE-L"] = 100 * math.fsum(rouge_l(bleu.tokenizer(r).split(), bleu.tokenizer(c).split())
                                        for r, c in zip(refs, hyps)) / len(refs)
    details = {"sacrebleu": importlib.metadata.version("sacrebleu"), "signature": str(bleu.get_signature()),
               "BLEU": "corpus; max orders 2 and 4; single reference",
               "ROUGE-L": "mean sentence LCS F1; sacreBLEU zh tokens"}
    return values, details


def model_manifest(path, filename, expected, files):
    hashes = {name: digest(path / name) for name in [filename, *files]}
    if hashes[filename] != expected:
        raise ValueError(f"Pinned weight digest mismatch: {path / filename}")
    return hashes


def semantic(examples, args, kind, db):
    import torch

    if kind == "BERTScore":
        files = model_manifest(args.bert, "model.safetensors", BERT_WEIGHTS, ["vocab.txt", "config.json", "tokenizer_config.json"])
        meta = dict(model="google-bert/bert-base-chinese", revision=BERT_REVISION, files=files, metric="BERTScore F1",
                    layers=8, idf=False, rescale_with_baseline=False, use_fast_tokenizer=False,
                    package=importlib.metadata.version("bert-score"))
    else:
        files = model_manifest(args.bleurt, "pytorch_model.bin", BLEURT_WEIGHTS,
                               ["spm.model", "config.json", "tokenizer_config.json", "special_tokens_map.json"])
        meta = dict(model="lucadiliello/BLEURT-20", revision=BLEURT_REVISION, files=files, metric="BLEURT raw logits",
                    max_length=512, package=importlib.metadata.version("bleurt-pytorch"))
    meta.update(transformers=importlib.metadata.version("transformers"), torch=torch.__version__, device=args.device)
    signature = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    counts = Counter((ref, hyp) for _, ref, hyp, _, _ in examples)
    scores = {(ref,hyp): score for ref,hyp,score in db.execute(
        "SELECT reference, candidate, score FROM scores WHERE metric=?", (signature,)) if (ref,hyp) in counts}
    todo = sorted(counts.keys() - scores.keys(), key=lambda pair: max(len(pair[0]), len(pair[1])))
    if todo:
        if kind == "BERTScore":
            from bert_score import BERTScorer
            scorer = BERTScorer(model_type=str(args.bert), num_layers=8, device=args.device, idf=False,
                                rescale_with_baseline=False, use_fast_tokenizer=False)

            def batch_score(pairs):
                # Official implementation deduplicates references/candidates inside each chunk.
                result = scorer.score([p[1] for p in pairs], [p[0] for p in pairs], batch_size=args.batch_size)
                return result[2].tolist()

            chunk_size = args.batch_size * 8
        else:
            from bleurt_pytorch import BleurtForSequenceClassification, BleurtTokenizer
            tokenizer = BleurtTokenizer.from_pretrained(str(args.bleurt), local_files_only=True)
            model = BleurtForSequenceClassification.from_pretrained(str(args.bleurt), local_files_only=True)
            model = model.to(args.device).eval()

            def batch_score(pairs):
                inputs = tokenizer([p[0] for p in pairs], [p[1] for p in pairs], truncation=True,
                                   max_length=512, padding=True, return_tensors="pt").to(args.device)
                return model(**inputs).logits.flatten().cpu().tolist()

            chunk_size = args.batch_size

        print(f"{kind}: {len(todo)} uncached / {len(counts)} unique pairs", flush=True)
        with torch.inference_mode():
            for i in range(0, len(todo), chunk_size):
                pairs = todo[i:i+chunk_size]
                values = batch_score(pairs)
                if len(values) != len(pairs) or not all(map(math.isfinite, values)):
                    raise ValueError(f"Invalid {kind} scores at batch {i}")
                results = dict(zip(pairs, values))
                with db:
                    db.executemany("INSERT OR REPLACE INTO scores VALUES (?,?,?,?)",
                                   [(signature, ref, hyp, score) for (ref, hyp), score in results.items()])
                scores.update(results)
                if i // chunk_size % 16 == 0 or i+chunk_size >= len(todo):
                    print(f"{kind}: {len(scores)}/{len(counts)} unique pairs", flush=True)
    return 100 * math.fsum(scores[pair] * count for pair, count in counts.items()) / sum(counts.values()), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path, help="JSONL (optionally .gz), 0-based raw dialog_index and turn_index, response, strategy")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=["service", "paper"], default="service")
    parser.add_argument("--metrics", nargs="+", choices=["lexical", "bert", "bleurt"], default=["lexical", "bert", "bleurt"])
    parser.add_argument("--allow-partial", action="store_true", help="score only present eligible targets and report coverage")
    parser.add_argument("--model-root", type=Path, default=Path("/root/csconv-paper-metrics-20261206/models"))
    parser.add_argument("--cache", type=Path, help="persistent SQLite semantic scores; defaults to output-directory/semantic-cache.sqlite")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.bert = args.model_root / "bert-base-chinese"
    args.bleurt = args.model_root / "BLEURT-20"
    args.cache = args.cache or args.out.parent / "semantic-cache.sqlite"
    paths = [p.resolve() for p in [args.out, args.predictions, args.data, args.cache]]
    if len(set(paths)) != len(paths) or min(args.batch_size, args.threads) < 1:
        parser.error("inputs, cache and output must differ; threads and batch size must be positive")
    examples, coverage = aligned(args.data, args.predictions, args.mode, args.allow_partial)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    values = {"ACC": None}
    protocol = {"scale": "score x 100; raw BLEURT scale is unconstrained", "rouge_and_semantic_aggregation": "one vote per scored supporter utterance"}
    if args.mode == "paper":
        correct = sum(isinstance(pred, str) and pred.strip() == label for _, _, _, label, pred in examples)
        values["ACC"] = 100 * correct / len(examples)
        coverage["strategy_correct"] = correct
        protocol["ACC"] = "exact canonical strategy label; missing/unparseable predictions count as incorrect"
    else:
        protocol["ACC"] = "not applicable: the service does not produce a paper strategy prediction"
    if "lexical" in args.metrics:
        scored, protocol["lexical"] = lexical(examples)
        values.update(scored)
    if {"bert", "bleurt"}.intersection(args.metrics):
        import torch
        torch.set_num_threads(args.threads)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(args.cache, timeout=120) as db:
            db.execute("CREATE TABLE IF NOT EXISTS scores(metric TEXT,reference TEXT,candidate TEXT,score REAL NOT NULL,"
                       "PRIMARY KEY(metric,reference,candidate))")
            for key, name in (("bert","BERTScore"),("bleurt","BLEURT")):
                if key in args.metrics:
                    values[name], protocol[name] = semantic(examples, args, name, db)
    result = dict(mode=args.mode, coverage=coverage, scores=values, scorer=protocol,
                  sha256={"data":digest(args.data), "predictions":digest(args.predictions), "script":digest(Path(__file__))})
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.out.parent, delete=False) as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, args.out)
    print(json.dumps({"coverage": coverage, "scores":values}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
