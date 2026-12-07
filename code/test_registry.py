"""Unit tests for registry.py. Every test works in a TEMPORARY folder that is deleted afterwards:
the real results/ folder is never touched."""
import math
import os
import tempfile
import unittest

import pandas as pd

import registry as rg


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = self._tmp.name
        self.fa, self.fb = os.path.join(self.d, "a.py"), os.path.join(self.d, "b.py")
        open(self.fa, "w").write("x = 1")
        open(self.fb, "w").write("y = 2")

    def tearDown(self):
        self._tmp.cleanup()

    def log(self, person="M5", model="xgb", metrics=None, **kw):
        args = dict(person=person, notebook="nb", model=model,
                    metrics={"a": 1.0, "b": 2.0} if metrics is None else metrics,
                    split="cv", seeds=[0, 1, 2], registry_dir=self.d)
        args.update(kw)
        return rg.log_run(**args)

    def path(self, person="M5"):
        return os.path.join(self.d, f"registry_{person}.csv")


class TestHashes(Base):
    def test_file_order_does_not_matter(self):
        self.assertEqual(rg.hash_files([self.fa, self.fb]), rg.hash_files([self.fb, self.fa]))

    def test_changed_file_changes_hash(self):
        before = rg.hash_files([self.fa, self.fb])
        open(self.fa, "w").write("x = 2")
        self.assertNotEqual(before, rg.hash_files([self.fa, self.fb]))

    def test_no_files_gives_empty_string(self):
        self.assertEqual(rg.hash_files([]), "")

    def test_config_hash_ignores_key_order(self):
        self.assertEqual(rg.config_hash({"B": 10000, "seed": 1}), rg.config_hash({"seed": 1, "B": 10000}))
        self.assertNotEqual(rg.config_hash({"B": 10000}), rg.config_hash({"B": 200}))


class TestLogRun(Base):
    def test_one_row_per_metric_same_run_id(self):
        rid = self.log(metrics={"pin_05": 4.758, "pin_10": 9.165, "pin_50": 40.758})
        t = pd.read_csv(self.path())
        self.assertEqual(list(t.columns), rg.COLUMNS)
        self.assertEqual(len(t), 3)
        self.assertEqual(set(t["run_id"]), {rid})
        self.assertAlmostEqual(float(t.loc[t.metric == "pin_10", "value"].iloc[0]), 9.165)

    def test_seeds_are_written_as_text(self):
        self.log(seeds=[2, 0, 1])
        self.assertEqual(pd.read_csv(self.path(), dtype={"seeds": str})["seeds"].iloc[0], "0;1;2")

    def test_two_runs_append_and_first_rows_are_untouched(self):
        self.log(model="xgb")
        with open(self.path(), "rb") as f:
            first = f.read()
        self.log(model="knn")
        with open(self.path(), "rb") as f:
            second = f.read()
        self.assertTrue(second.startswith(first))                       # old bytes unchanged, new rows at the end
        self.assertEqual(second.decode().count("run_id,timestamp"), 1)   # header written only once
        self.assertEqual(len(pd.read_csv(self.path())), 4)

    def test_duplicate_run_id_refused_and_file_unchanged(self):
        rid = self.log(run_id="M5_fixed_id")
        with open(self.path(), "rb") as f:
            before = f.read()
        with self.assertRaises(ValueError):
            self.log(run_id="M5_fixed_id")
        with open(self.path(), "rb") as f:
            self.assertEqual(f.read(), before)

    def test_fingerprints_are_recorded(self):
        self.log(config={"B": 10000}, code_files=[self.fa, self.fb], data_files=[self.fa])
        t = pd.read_csv(self.path())
        self.assertEqual(t["code_sha256"].iloc[0], rg.hash_files([self.fa, self.fb]))
        self.assertEqual(t["data_sha256"].iloc[0], rg.hash_files([self.fa]))
        self.assertEqual(t["config_hash"].iloc[0], rg.config_hash({"B": 10000}))


class TestRefusals(Base):
    def _refused(self, **kw):
        with self.assertRaises(ValueError):
            self.log(**kw)
        self.assertFalse(os.path.exists(self.path(kw.get("person", "M5"))))   # nothing was written

    def test_bad_person(self):
        self._refused(person="M7")

    def test_bad_split(self):
        self._refused(split="val")

    def test_test_split_needs_the_flag(self):
        self._refused(split="test")

    def test_test_split_with_the_flag_works(self):
        self.log(split="test", allow_test=True)
        self.assertEqual(pd.read_csv(self.path())["split"].iloc[0], "test")

    def test_no_metrics(self):
        self._refused(metrics={})

    def test_nan_inf_bool_and_text_metrics(self):
        for bad in (float("nan"), float("inf"), True, "3.2"):
            self._refused(metrics={"a": bad})


class TestMerge(Base):
    def test_merge_two_people_and_leave_member_files_alone(self):
        r1 = self.log(person="M5", metrics={"a": 1.0})
        r2 = self.log(person="M2", model="knn", metrics={"a": 2.0, "b": 3.0})
        with open(self.path("M5"), "rb") as f:
            m5_before = f.read()
        m = rg.merge_registries(self.d)
        self.assertEqual(len(m), 3)
        self.assertEqual(set(m["run_id"]), {r1, r2})
        self.assertTrue(os.path.exists(os.path.join(self.d, "registry.csv")))
        self.assertFalse(os.path.exists(os.path.join(self.d, "registry.csv.tmp")))
        with open(self.path("M5"), "rb") as f:
            self.assertEqual(f.read(), m5_before)

    def test_merge_can_be_repeated_without_duplicating(self):
        self.log(person="M5")
        rg.merge_registries(self.d)
        again = rg.merge_registries(self.d)          # the merged file itself must not be read as an input
        self.assertEqual(len(again), 2)

    def test_same_run_id_and_metric_in_two_files_rejected(self):
        self.log(person="M5", run_id="shared", metrics={"a": 1.0})
        self.log(person="M2", run_id="shared", metrics={"a": 1.0})
        with self.assertRaises(ValueError):
            rg.merge_registries(self.d)

    def test_row_written_by_someone_else_rejected(self):
        self.log(person="M2")
        t = pd.read_csv(self.path("M2")); t["person"] = "M5"
        t.to_csv(self.path("M2"), index=False)
        with self.assertRaises(ValueError):
            rg.merge_registries(self.d)

    def test_wrong_columns_rejected(self):
        self.log(person="M2")
        t = pd.read_csv(self.path("M2")).drop(columns=["notebook"])
        t.to_csv(self.path("M2"), index=False)
        with self.assertRaises(ValueError):
            rg.merge_registries(self.d)

    def test_correction_row_must_point_to_a_real_run(self):
        old = self.log(person="M5", metrics={"a": 1.0})
        self.log(person="M5", metrics={"a": 1.5}, corrects=old)
        self.assertEqual(len(rg.merge_registries(self.d)), 2)       # valid pointer: accepted
        self.log(person="M5", metrics={"a": 2.0}, corrects="no_such_run")
        with self.assertRaises(ValueError):
            rg.merge_registries(self.d)

    def test_seeds_stay_text_after_merge(self):
        self.log(person="M5", seeds=[0])
        self.assertEqual(rg.merge_registries(self.d)["seeds"].iloc[0], "0")

    def test_no_files_rejected(self):
        with self.assertRaises(ValueError):
            rg.merge_registries(self.d)


def run_all():
    """Run every test above and print a clear verdict."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__, fromlist=["x"]))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    print("ALL TESTS PASSED" if result.wasSuccessful() else "SOME TESTS FAILED")
    return result.wasSuccessful()


class TestMergeSkip(Base):
    """merge_registries(on_bad_layout='skip'): teammates' files in another layout are listed, not hidden, not changed."""
    def _wide_file(self, name):
        p = os.path.join(self.d, name)
        pd.DataFrame({"timestamp_utc": ["2026-11-25"], "person": ["M2"], "model": ["naive"],
                      "median_error_km": [385.0]}).to_csv(p, index=False)
        return p

    def test_default_still_stops_on_a_different_layout(self):
        self.log(person="M5")
        self._wide_file("registry_M2.csv")
        with self.assertRaises(ValueError):
            rg.merge_registries(self.d)

    def test_skip_merges_standard_files_and_lists_the_others(self):
        self.log(person="M5")
        wide = self._wide_file("registry_M2.csv")
        with open(wide, "rb") as f:
            before = f.read()
        m = rg.merge_registries(self.d, on_bad_layout="skip")
        self.assertEqual(set(m["person"]), {"M5"})                      # nothing from the skipped file leaks in
        self.assertEqual([n for n, _ in m.attrs["skipped"]], ["registry_M2.csv"])
        with open(wide, "rb") as f:
            self.assertEqual(f.read(), before)                          # the teammate's file is untouched
        self.assertTrue(os.path.exists(os.path.join(self.d, "registry.csv")))

    def test_skip_also_lists_misnamed_registry_files(self):
        self.log(person="M5")
        self._wide_file("registry_M4_provisional.csv")
        m = rg.merge_registries(self.d, on_bad_layout="skip")
        self.assertIn("registry_M4_provisional.csv", [n for n, _ in m.attrs["skipped"]])

    def test_skip_with_no_standard_file_is_an_error(self):
        self._wide_file("registry_M2.csv")
        with self.assertRaises(ValueError):
            rg.merge_registries(self.d, on_bad_layout="skip")

    def test_unknown_option_refused(self):
        self.log(person="M5")
        with self.assertRaises(ValueError):
            rg.merge_registries(self.d, on_bad_layout="ignore")

    def test_normal_merge_has_empty_skipped_list(self):
        self.log(person="M5"); self.log(person="M3", model="rf")
        m = rg.merge_registries(self.d, on_bad_layout="skip")
        self.assertEqual(m.attrs["skipped"], [])
        self.assertEqual(set(m["person"]), {"M3", "M5"})


class TestPlainHash(Base):
    """One data file -> its plain SHA-256 (comparable with the freeze manifest); several files -> combined."""
    def test_single_file_hash_is_the_plain_sha256(self):
        p = os.path.join(self.d, "t.bin")
        open(p, "wb").write(b"abc")
        known = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"   # the well-known SHA-256 of "abc"
        self.assertEqual(rg.hash_files([p]), known)
        self.assertEqual(rg.hash_files([p]), rg.sha256_file(p))

    def test_several_files_are_still_combined_and_order_free(self):
        self.assertNotEqual(rg.hash_files([self.fa, self.fb]), rg.sha256_file(self.fa))
        self.assertEqual(rg.hash_files([self.fa, self.fb]), rg.hash_files([self.fb, self.fa]))

    def test_file_hashes_lists_each_file(self):
        h = rg.file_hashes([self.fa, self.fb])
        self.assertEqual(set(h), {"a.py", "b.py"})
        self.assertEqual(h["a.py"], rg.sha256_file(self.fa))


class TestOfficialRun(Base):
    """log_official_run: the G2 audit rules (plain data_v1.parquet hash from the manifest, non-empty code_sha256)."""
    def setUp(self):
        super().setUp()
        self.data = os.path.join(self.d, "data_v1.parquet")
        open(self.data, "wb").write(b"pretend parquet bytes")
        self.expected = rg.sha256_file(self.data)

    def _official(self, **kw):
        args = dict(person="M5", notebook="nb", model="xgb", metrics={"median_km": 337.6}, split="cv",
                    seeds=[0, 1, 2], config={"B": 10000}, code_files=[self.fa, self.fb], data_file=self.data,
                    expected_data_sha256=self.expected, registry_dir=self.d)
        args.update(kw)
        return rg.log_official_run(**args)

    def test_row_carries_plain_data_hash_and_nonempty_code_hash(self):
        self._official()
        t = pd.read_csv(self.path())
        self.assertEqual(t["data_sha256"].iloc[0], self.expected)           # plain file hash, as in the manifest
        self.assertTrue(isinstance(t["code_sha256"].iloc[0], str) and len(t["code_sha256"].iloc[0]) == 64)
        self.assertEqual(t["config_hash"].iloc[0], rg.config_hash({"B": 10000, "status": "official"}))

    def test_wrong_data_hash_refused_and_nothing_written(self):
        with self.assertRaises(ValueError):
            self._official(expected_data_sha256="0" * 64)
        self.assertFalse(os.path.exists(self.path()))

    def test_empty_code_files_refused(self):
        with self.assertRaises(ValueError):
            self._official(code_files=[])
        self.assertFalse(os.path.exists(self.path()))

    def test_changed_data_file_refused(self):
        open(self.data, "wb").write(b"someone changed the data")
        with self.assertRaises(ValueError):
            self._official()

    def test_same_run_id_twice_refused(self):
        self._official(run_id="r1")
        with self.assertRaises(ValueError):
            self._official(run_id="r1")

    def test_test_split_still_needs_allow_test(self):
        with self.assertRaises(ValueError):
            self._official(split="test")
