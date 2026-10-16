"""Exercise saved-result verification, including corrupted evidence."""
import importlib.abc
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap import REFERENCE
from verify_results import verify_artifacts, verify_case, verify_saved


class BlockJax(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        packages = ('jax', 'JAXSpatialGEV', 'lrsol_asis_gev')
        if fullname.split('.')[0] in packages:
            raise ImportError('Saved-result verification must not import JAX')
        return None


class SavedResultTests(unittest.TestCase):
    """Reject corrupted evidence and verify frozen numerical comparisons."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(
            prefix='spatialgev_checks_')
        cls.root = Path(cls.temporary.name)
        cls.case = cls.root / 'seed_28'
        shutil.copytree(REFERENCE / 'seed_28', cls.case)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def edit_json(self, filename, change):
        path = self.case / filename
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        data = json.loads(original)
        change(data)
        path.write_text(json.dumps(data))

    def test_all_reference_results_without_jax(self):
        blocker = BlockJax()
        sys.meta_path.insert(0, blocker)
        try:
            with mock.patch('subprocess.run', side_effect=AssertionError(
                    'Saved-result verification must not execute R')):
                results = verify_saved()
        finally:
            sys.meta_path.remove(blocker)
        self.assertEqual(len(results), 10)
        self.assertTrue(all(r['aligned_passed'] for r in results))

    def test_changed_mean_with_forged_pass_flags(self):
        self.edit_json('jax.json', lambda x: x['mean'].__setitem__(0,
                       x['mean'][0] + .1))
        with self.assertRaisesRegex(ValueError, 'Aligned comparison failed'):
            verify_case(self.case)

    def test_changed_covariance(self):
        self.edit_json('jax.json', lambda x: x['covariance'][0].__setitem__(0,
                       x['covariance'][0][0] + 1.))
        with self.assertRaises(ValueError):
            verify_case(self.case)

    def test_changed_probe_gradient(self):
        self.edit_json('jax_probes.json', lambda x: x['probes'][0][
                       'marginal_gradient'].__setitem__(0, 100.))
        with self.assertRaisesRegex(ValueError, 'Aligned comparison failed'):
            verify_case(self.case)

    def test_changed_thresholds(self):
        self.edit_json('comparison.json', lambda x: x['tolerances'].update(
                       joint_mean_max_abs=100.))
        with self.assertRaisesRegex(ValueError, 'Acceptance tolerances'):
            verify_case(self.case)

    def test_bad_r_convergence(self):
        self.edit_json('reference.json', lambda x: x['native'][
                       'gradient'].__setitem__(0, .1))
        with self.assertRaisesRegex(ValueError, 'nonstationary'):
            verify_case(self.case)

    def test_duplicate_stations(self):
        def duplicate(data):
            data['station_vertices'][0] = data['station_vertices'][1]

        self.edit_json('inputs.json', duplicate)
        with self.assertRaisesRegex(ValueError, 'station vertices'):
            verify_case(self.case)

    def test_missing_evidence(self):
        path = self.case / 'jax_probes.json'
        temporary = path.with_suffix('.missing')
        path.rename(temporary)
        self.addCleanup(temporary.rename, path)
        with self.assertRaisesRegex(ValueError, 'Missing evidence'):
            verify_case(self.case)

    def test_manifest_rejects_tampering(self):
        source = REFERENCE / 'artifact_manifest.json'
        target = self.root / source.name
        manifest = json.loads(source.read_text())
        manifest['files'] = {key: value for key, value in
                             manifest['files'].items()
                             if key.startswith('seed_28/')}
        target.write_text(json.dumps(manifest))
        self.addCleanup(target.unlink)
        verify_artifacts(self.root)
        self.edit_json('comparison.json', lambda x: x.update(seed=999))
        with self.assertRaisesRegex(ValueError, 'artifact changed'):
            verify_artifacts(self.root)

    def test_probe_cannot_escape_case(self):
        self.edit_json('jax_probes.json', lambda x: x['probes'][0].__setitem__(
                       'field_hessian_file', '../../outside.mtx'))
        with self.assertRaisesRegex(ValueError, 'escapes case'):
            verify_case(self.case)

    def test_summary_rejects_forged_aggregate(self):
        from run_batch import write_report
        from bootstrap import CONFIG

        settings = {key: CONFIG[key] for key in ('size', 'stations', 'blocks')}
        settings['seeds'] = [28]
        result = json.loads((self.case / 'comparison.json').read_text())
        write_report(self.root, settings, [result], [], 'completed')
        for name in ('summary.txt', 'summary.json', 'summary.csv'):
            self.addCleanup((self.root / name).unlink)
        summary = self.root / 'summary.json'
        data = json.loads(summary.read_text())
        data['aggregate']['completed'] = 999
        summary.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'aggregate mismatch'):
            verify_saved(self.root, [28])


if __name__ == '__main__':
    unittest.main()
