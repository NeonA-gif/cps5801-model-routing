"""Consistency audit for the NEW local GPU runs E05/E06 (not the historical checkpoint)."""
import json, hashlib, math
from pathlib import Path
ROOT = Path(__file__).resolve().parent


def main():
    selected = json.loads((ROOT / 'data/selected_mmlu.json').read_text(encoding='utf-8'))
    assert len(selected) == 120
    cal = {r['question'] for r in selected if r['split'] == 'calibration'}
    test = {r['question'] for r in selected if r['split'] == 'test'}
    assert not cal & test
    expected = {r['id'] for r in selected}
    raw, parsed = [], []
    test_confidence_counts = {}
    for size, rid in [('0.5', 'E05'), ('1.5', 'E06')]:
        r = [json.loads(x) for x in (ROOT / f'runs/{rid}_{size}b.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(r) == 120 and {x['id'] for x in r} == expected
        assert all(x['tokens_evaluated'] > 0 and x['tokens_predicted'] > 0 for x in r)
        assert all(x['run_id'] == rid for x in r)
        raw.append({x['id']: x for x in r})
        parsed_rows = json.loads((ROOT / f'runs/parsed_gpu_{size}b.json').read_text(encoding='utf-8'))
        assert len(parsed_rows) == 120 and {x['id'] for x in parsed_rows} == expected
        parsed.append({x['id']: x for x in parsed_rows})
        test_rows = [x for x in parsed_rows if x['split'] == 'test']
        assert len(test_rows) == 60
        test_confidence_counts[size] = {
            'n': sum(x['confidence'] is not None for x in test_rows),
            'missing': sum(x['confidence'] is None for x in test_rows),
        }
    assert all(raw[0][i]['prompt_sha256'] == raw[1][i]['prompt_sha256'] for i in expected)
    decisions = json.loads((ROOT / 'runs/gpu_gate_decisions.json').read_text())
    assert len(decisions) == 60
    m = json.loads((ROOT / 'runs/gpu_metrics.json').read_text())
    for size in ('0.5', '1.5'):
        calibration = m['models'][size]['calibration']
        assert calibration['n'] == test_confidence_counts[size]['n']
        assert calibration['missing'] == test_confidence_counts[size]['missing']
        assert calibration['n'] + calibration['missing'] == 60
    for row in m['routing']:
        name = row['method']
        if name.startswith('G-'):
            assert sum(d['gates'][name] for d in decisions) == row['escalations']
            correct = sum(parsed[1 if d['gates'][name] else 0][d['id']]['correct'] for d in decisions)
            assert correct == row['correct'] and math.isclose(correct / 60, row['accuracy'])
    report = {
        'status': 'passed',
        'scope': 'NEW local GPU reproduction runs E05/E06 - NOT the historical CPU checkpoint and NOT A5000',
        'raw_generations': 240,
        'calibration_questions': 60,
        'test_questions': 60,
        'checks': ['disjoint questions', 'identical prompts across models', 'positive token counts',
                   'correct run IDs on every record', 'all four gate counts and accuracy match decisions',
                   'confidence denominators match test records'],
        'hardware': json.loads(Path('runs/gpu_events.jsonl').read_text(encoding='utf-8').splitlines()[0])['hardware'],
    }
    (ROOT / 'runs/gpu_audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
