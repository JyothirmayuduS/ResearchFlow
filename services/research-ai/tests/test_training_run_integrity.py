import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from training.run_integrity import (dpo_reference_digest, require_empty_output,
                                    snapshot_adapter, verify_exports, write_manifest)


class Param:
    def __init__(self, data, trainable=False):
        self.data = data
        self.requires_grad = trainable
        self.dtype = 'fake-fp32'
        self.shape = (len(data),)


class Model:
    def __init__(self):
        self.peft_config = {'default': object(), 'ref': object()}
        self.params = {'layer.lora_A.default.weight': Param(b'aa', True),
                       'layer.lora_A.ref.weight': Param(b'aa'),
                       'layer.base.weight': Param(b'base')}

    def named_parameters(self):
        return self.params.items()


class IntegrityTests(unittest.TestCase):
    def digest(self, model, initial=True):
        return dpo_reference_digest(model, equal=lambda p, q: p.data == q.data,
                                    tensor_bytes=lambda p: p.data, compare_initial=initial)

    def adapter(self, path):
        path.mkdir()
        (path/'adapter_model.safetensors').write_bytes(b'fixture-only')
        (path/'adapter_config.json').write_text('{"peft_type":"LORA"}')
        (path/'tokenizer_config.json').write_text('{}')
        return snapshot_adapter(path)

    def test_reference_digest_unchanged_when_only_policy_changes(self):
        m = Model()
        before = self.digest(m)
        m.params['layer.lora_A.default.weight'].data = b'bb'
        self.assertEqual(before, self.digest(m, False))
        with self.assertRaisesRegex(ValueError, 'does not exactly match'):
            self.digest(m)
        m.params['layer.lora_A.ref.weight'].data = b'cc'
        self.assertNotEqual(before, self.digest(m, False))

    def test_missing_reference_rejected(self):
        m = Model(); m.peft_config.pop('ref')
        with self.assertRaisesRegex(ValueError, 'frozen SFT reference'):
            self.digest(m)

    def test_unmatched_reference_rejected(self):
        m = Model(); del m.params['layer.lora_A.ref.weight']
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.digest(m)

    def test_trainable_base_or_reference_rejected(self):
        for name in ('layer.lora_A.ref.weight', 'layer.base.weight'):
            m = Model(); m.params[name].requires_grad = True
            with self.assertRaisesRegex(ValueError, 'must be frozen'):
                self.digest(m)

    def test_frozen_policy_rejected(self):
        m = Model(); m.params['layer.lora_A.default.weight'].requires_grad = False
        with self.assertRaisesRegex(ValueError, 'train only'):
            self.digest(m)

    def test_saved_sft_remains_verifiable_if_dpo_interrupted(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); require_empty_output(root)
            snapshot = self.adapter(root/'sft_final')
            manifest = {'schema': 1, 'phase': 'sft_complete', 'exports': {'sft_final':snapshot}}
            write_manifest(root, manifest)
            manifest['phase'] = 'dpo_running'; write_manifest(root, manifest)
            self.assertEqual(verify_exports(root)['verified_exports'], ['sft_final'])
            self.assertFalse(verify_exports(root)['release_eligible'])
            (root/'sft_final'/'adapter_model.safetensors').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'hash or file inventory mismatch'):
                verify_exports(root)

    def test_existing_output_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'backup.zip').write_bytes(b'original')
            with self.assertRaisesRegex(ValueError, 'protect existing checkpoints'):
                require_empty_output(root)
            self.assertEqual((root/'backup.zip').read_bytes(), b'original')

    def test_missing_and_unexpected_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); path=root/'sft_final'; self.adapter(path)
            (path/'unsafe.bin').write_bytes(b'not a pickle')
            with self.assertRaisesRegex(ValueError, 'Unexpected adapter export entry'):
                snapshot_adapter(path)
            (path/'unsafe.bin').unlink(); (path/'adapter_config.json').unlink()
            with self.assertRaisesRegex(ValueError, 'Incomplete adapter export'):
                snapshot_adapter(path)

    def test_false_dpo_completion_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); snapshot=self.adapter(root/'sft_final')
            write_manifest(root, {'schema':1, 'phase':'dpo_complete','exports':{'sft_final':snapshot}})
            with self.assertRaisesRegex(ValueError, 'DPO completion without verified export'):
                verify_exports(root)

    def test_complete_dpo_requires_same_reference_digest(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); sft=self.adapter(root/'sft_final'); dpo=self.adapter(root/'dpo_final')
            manifest={'schema':1,'phase':'dpo_complete','exports':{'sft_final':sft,'dpo_final':dpo},
                      'dpo_reference':{'kind':'frozen_sft_adapter','before_sha256':'a'*64,'after_sha256':'a'*64}}
            write_manifest(root, manifest, initial=True)
            self.assertEqual(verify_exports(root)['verified_exports'], ['dpo_final','sft_final'])
            with self.assertRaises(FileExistsError):
                write_manifest(root, manifest, initial=True)
            manifest['dpo_reference']['after_sha256']='b'*64; write_manifest(root,manifest)
            with self.assertRaisesRegex(ValueError, 'unchanged reference digest'):
                verify_exports(root)

    def test_audit_only_fails_closed_before_ml_dependencies(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'sft_train.jsonl'; path.write_text('{}\n')
            run=subprocess.run([sys.executable,'training/train_hf_lora.py','--audit-only','--sft-data',str(path)],capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertNotIn('Missing ML dependency', run.stderr)
            self.assertNotIn('[train] model=', run.stdout)


if __name__ == '__main__':
    unittest.main()
