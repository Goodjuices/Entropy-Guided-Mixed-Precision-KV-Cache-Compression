"""Member B: guard against invalid gates, data leakage, and mixed resume results."""
import json

import pytest

from scripts.run_full_cache import (PROMPT, fingerprint, read_results, read_splits,
                                   retrieval_score, select_examples, summarize)


def test_official_metric_is_not_substring_match():
    assert retrieval_score('Paragraph 17', 'Paragraph 7') == 0
    assert retrieval_score('7 or 8', 'Paragraph 7') == .5
    assert retrieval_score('7 7', 'Paragraph 7') == 1
    assert retrieval_score('No answer', 'Paragraph 7') == 0


def test_split_manifest_validates_coverage_and_order(tmp_path):
    examples = [{'_id': str(i)} for i in range(200)]
    manifest = {'tune': [str(i) for i in range(19, -1, -1)],
                'test': [str(i) for i in range(20, 200)]}
    path = tmp_path / 'splits.json'
    path.write_text(json.dumps(manifest))
    splits = read_splits(path, examples)
    assert select_examples(examples, splits, 'tune')[0]['_id'] == '19'
    manifest['test'][0] = '19'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='disjoint'):
        read_splits(path, examples)
    with pytest.raises(ValueError, match='required'):
        select_examples(examples, None, 'tune')


def test_gate_requires_all_twenty_successful_tuning_runs():
    tune = [str(i) for i in range(20)]
    rows = {i: {'id': i, 'status': 'ok', 'correct': int(i) < 6, 'score': float(int(i) < 6)} for i in tune}
    assert summarize(rows, tune, tune)['tuning_gate'] == 'pass'
    rows['0']['correct'] = False
    assert summarize(rows, tune, tune)['tuning_gate'] == 'below_30_percent'
    rows['0']['status'] = 'oom'
    assert summarize(rows, tune, tune)['tuning_gate'] == 'incomplete'
    assert not summarize(rows, tune, tune)['all_inputs_succeeded']
    assert summarize(rows, tune[:3], tune)['tuning_gate'] == 'not_evaluated'
    assert summarize(rows, tune, tune, 'snapkv')['tuning_gate'] == 'not_evaluated'


def test_resume_rejects_configuration_change_and_partial_lines(tmp_path):
    path = tmp_path / 'out.jsonl'
    a, b = fingerprint({'window': 32}), fingerprint({'window': 64})
    path.write_text(json.dumps({'run_id': a, 'id': 'one', 'status': 'ok'}) + '\n')
    assert list(read_results(path, a)) == ['one']
    with pytest.raises(ValueError, match='different run'):
        read_results(path, b)
    with path.open('a') as out:
        out.write('{"id":')
    with pytest.raises(ValueError, match='line 2'):
        read_results(path, a)


def test_missing_records_cannot_look_complete():
    assert not summarize({}, ['1'])['all_inputs_succeeded']
    assert summarize({}, ['1'])['accuracy_successful'] is None


def test_cli_runs_resumes_and_records_oom(tmp_path, monkeypatch):
    import torch
    import transformers
    from types import SimpleNamespace
    from scripts.run_full_cache import main
    import kvcomp.runner as runner

    class Tok:
        is_fast = False
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs['truncation'] is False
            return torch.tensor([[ord(c) for c in messages[0]['content']]])
        def decode(self, ids, **kwargs):
            return ''.join(chr(i) for i in ids)
    class Model:
        device = torch.device('cpu')
        def to(self, device):
            return self
        def eval(self):
            return self
        def forward(self, logits_to_keep=None):
            pass
    monkeypatch.setattr(transformers.AutoConfig, 'from_pretrained', lambda *a, **k:
        SimpleNamespace(max_position_embeddings=32768, _commit_hash='fixed',
                        hidden_size=32, num_attention_heads=4, num_hidden_layers=2,
                        num_key_value_heads=2))
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *a, **k: Tok())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', lambda *a, **k: Model())
    calls = []
    def generate(model, tok, ids, cfg, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise torch.OutOfMemoryError('test OOM')
        return 'Paragraph 7', {'n_input_tokens': ids.shape[1], 'ttft_s': .01, 'n_new_tokens': 3}
    monkeypatch.setattr(runner, 'generate', generate)
    data, out = tmp_path/'data.jsonl', tmp_path/'out.jsonl'
    examples = [{'_id': str(i), 'input': 'abstract', 'context': 'paragraphs', 'answers': ['Paragraph 7']}
                for i in range(200)]
    data.write_text(''.join(json.dumps(e)+'\n' for e in examples))
    argv = ['--data', str(data), '--out', str(out), '--limit', '3', '--device', 'cpu', '--adapter', 'builtin']
    assert main(argv) == 1
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r['status'] for r in rows] == ['ok', 'oom', 'ok']
    assert rows[1]['oom'] and rows[1]['n_input_tokens'] > 0
    assert rows[0]['peak_memory_bytes'] is None
    assert main(argv) == 1  # resume skips both successful rows and recorded failures
    assert len(calls) == 3
    assert main(argv + ['--retry-failures']) == 0
    assert len(calls) == 4
    summary = json.loads(out.with_suffix('.summary.json').read_text())
    assert summary['all_inputs_succeeded'] and summary['tuning_gate'] == 'not_evaluated'
    with pytest.raises(ValueError, match='different run'):
        main(argv + ['--dtype', 'float32'])
