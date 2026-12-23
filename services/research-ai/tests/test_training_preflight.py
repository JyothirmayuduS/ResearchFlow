import json
import tempfile
import unittest
from pathlib import Path

from training.train_hf_lora import preflight_rows


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, return_dict):
        return list(range(sum(len(m['content'].split()) + 2 for m in messages)))


class TrainingPreflightTests(unittest.TestCase):
    def check(self, row, limit, *, dpo=False):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'examples.jsonl'
            path.write_text(json.dumps(row) + '\n', encoding='utf-8')
            return preflight_rows(str(path), FakeTokenizer(), limit, dpo=dpo)

    def test_complete_target_fits(self):
        row = {'messages': [{'role': 'user', 'content': 'one two'}, {'role': 'assistant', 'content': 'three four'}]}
        self.assertEqual(self.check(row, 8)['longest_sequence'], 8)

    def test_rejects_truncated_target(self):
        row = {'id': 'long', 'messages': [{'role': 'user', 'content': 'one two three'}, {'role': 'assistant', 'content': 'four five'}]}
        with self.assertRaisesRegex(ValueError, 'long: 9 tokens'):
            self.check(row, 7)

    def test_checks_rejected_dpo_completion_too(self):
        row = {'prompt': [{'role': 'user', 'content': 'one'}], 'chosen': [{'role': 'assistant', 'content': 'two'}], 'rejected': [{'role': 'assistant', 'content': 'three four five six'}]}
        with self.assertRaisesRegex(ValueError, '9 tokens'):
            self.check(row, 6, dpo=True)

    def test_rejects_missing_assistant_target(self):
        with self.assertRaisesRegex(ValueError, 'no complete assistant target'):
            self.check({'messages': [{'role': 'user', 'content': 'one'}]}, 20)
