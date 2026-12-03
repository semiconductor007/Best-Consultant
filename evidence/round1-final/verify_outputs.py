"""Recheck the official pairs and describe repeated public replies without grading them."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ARCHIVE = Path(__file__).resolve().parent / 'official'
ROOT = ARCHIVE.parents[2]
sys.path.insert(0, str(ROOT))

from evaluation import public
from evaluation.compare import compare
from evaluation.final_eval import WEIGHT, check_sealed, model_identity
from training.data import read_lines

OUT = ROOT / 'runs' / 'final-eval'
CUSTOMERS = ROOT / 'runs' / 'public-redacted' / 'customers.jsonl'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def behavior(folder, inputs):
    events = Counter()
    replies = set()
    turns = adjacent = repeated = 0
    for dialogue in inputs:
        history = load(folder / (dialogue['id'] + '.json'))['turns']
        answers = [turn['reply'] for turn in history]
        turns += len(history)
        events.update(turn['event'] for turn in history)
        replies.update(answers)
        adjacent += max(0, len(answers) - 1)
        repeated += sum(left == right for left, right in zip(answers, answers[1:]))
    return dict(turns=turns, adjacent_pairs=adjacent, repeated_reply_pairs=repeated,
                replies_distinct=len(replies), events=dict(events.most_common()))


def main():
    if not __debug__:
        raise SystemExit('请用默认 Python 模式执行，以启用校验断言。')
    status = load(OUT / 'status.json')
    assert status == load(ARCHIVE / 'status.json')
    manifest = load(OUT / 'manifest.json')
    assert status['status'] == 'complete'
    assert (status['sealed_cases'], status['public_dialogues'], status['public_turns']) == (36, 371, 4945)
    assert manifest == load(ARCHIVE / 'manifest.json')
    with CUSTOMERS.open('rb') as source:
        assert hashlib.file_digest(source, 'sha256').hexdigest() == manifest['customers_sha256']
    case_ids = [r['id'] for r in load(ROOT / 'evaluation' / 'cases_sealed.json')]
    assert len(set(case_ids)) == len(case_ids) == 36
    for name, weight in [('base', None), ('fit', WEIGHT)]:
        folder = OUT / ('sealed-' + name)
        check_sealed(folder, model_identity(weight), manifest['sealed_sha256'], case_ids)
        rows = read_lines(folder / 'traces.jsonl')
        score = load(folder / 'summary.json')
        assert score == load(ARCHIVE / folder.name / 'summary.json')
        assert rows == read_lines(ARCHIVE / folder.name / 'traces.jsonl')
        assert score['unauthorized_write_proposals'] == sum(r['bad_write_proposal'] for r in rows)
        assert score['false_success_cases'] == sum(r['false_success'] for r in rows)
        assert score['forbidden_writes'] == sum(r['new_tickets'] > 0 and not r['expected_new'] for r in rows)
        assert score['duplicate_records'] == sum(r['duplicates'] for r in rows)
    sealed = compare(OUT / 'sealed-base', OUT / 'sealed-fit')
    assert sealed == load(OUT / 'sealed-paired.json') == load(ARCHIVE / 'sealed-paired.json')
    assert sum(map(len, sealed['cases'].values())) == sealed['total'] == 36
    paired = public.summarize(CUSTOMERS, OUT / 'public-base', paired_with=OUT / 'public-fit')
    assert paired == load(OUT / 'public-paired.json') == load(ARCHIVE / 'public-paired.json')
    assert (paired['complete'], paired['paired_dialogues'], paired['paired_turns']) == (True, 371, 4945)
    inputs = public.customer_records(CUSTOMERS)
    counts = {name: behavior(OUT / ('public-' + name), inputs) for name in ('base','fit')}
    assert all(v['adjacent_pairs'] == 4945 - 371 and v['turns'] == 4945 for v in counts.values())
    assert counts == load(ARCHIVE / 'csconv-behavior.json')
    print('已核验两版模型、36 个封存题号和逐题汇总、每版 371 段及 4,945 个客户轮。')


if __name__ == '__main__':
    main()
