import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kyty_manifest_variants


MANIFEST = """# kyty pipeline manifest v1
M 000000000001 vs code=0000000000000001 si=a sb=x ss=q wave=1
M 000000000002 vs code=0000000000000001 si=b sb=y ss=r wave=2 ud=1
M 000000000003 vs code=0000000000000002 si=c
M 000000000004 mesh code=0000000000000001 si=a
M 000000000005 ps code=0000000000000003
M 000000000006 cs code=0000000000000004
P v=000000000001 p=000000000005
T 000000000001 ignored=payload
"""


class ManifestVariantsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name, text):
        path = self.folder / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_counts_groups_by_stage_and_code(self):
        result = kyty_manifest_variants.count(
            self.write("CUSA00001_01.000.000.kpm", MANIFEST))
        self.assertEqual(result["title"], "CUSA00001_01.000.000")
        self.assertEqual(result["modules"], 6)
        self.assertEqual(result["pipelines"], 1)
        self.assertEqual(list(result["stages"]), ["vs", "mesh", "ps", "cs"])
        self.assertEqual(result["stages"]["vs"], {
            "programs": 2,
            "modules": 3,
            "histogram": {1: 1, 2: 1},
            "maximum": 2,
            "split_programs": 1,
            "differences": {
                "images": 1,
                "buffers": 1,
                "samplers": 1,
                "interface": 0,
                "other": 1,
            },
        })
        self.assertEqual(result["stages"]["mesh"]["programs"], 1)
        self.assertEqual(result["stages"]["mesh"]["histogram"], {1: 1})
        self.assertEqual(result["stages"]["ps"]["maximum"], 1)
        self.assertEqual(result["stages"]["cs"]["maximum"], 1)

    def test_changes_together_and_missing_resource_fields_are_nonexclusive(self):
        text = """# kyty pipeline manifest v1
M a vs code=1 si=a sb=x
M b vs code=1 sb=y
M c vs code=1 si=b
M d vs code=2
"""
        differences = kyty_manifest_variants.count(self.write("split.kpm", text))[
            "stages"]["vs"]["differences"]
        self.assertEqual(differences, {
            "images": 1,
            "buffers": 1,
            "samplers": 0,
            "interface": 0,
            "other": 0,
        })

    def test_interface_fields_are_separate_from_execution_and_output_fields(self):
        text = """# kyty pipeline manifest v1
M a vs code=1 attr=x wave=32 scratch=4 lds=8 pbmask=1 async=1
M b vs code=1 attr=y wave=64 scratch=5 lds=9 pbmask=2 async=0
"""
        differences = kyty_manifest_variants.count(self.write("fields.kpm", text))[
            "stages"]["vs"]["differences"]
        self.assertEqual(differences["interface"], 1)
        self.assertEqual(differences["other"], 1)

    def test_pixel_input_and_export_mappings_are_interface_fields(self):
        text = """# kyty pipeline manifest v1
M a ps code=1 in=1 emap=2
M b ps code=1 in=3 emap=4
"""
        differences = kyty_manifest_variants.count(self.write("pixel.kpm", text))[
            "stages"]["ps"]["differences"]
        self.assertEqual(differences["interface"], 1)
        self.assertEqual(differences["other"], 0)

    def test_all_stage_order_and_equal_codes_are_isolated(self):
        lines = ["# kyty pipeline manifest v1"]
        for index, stage in enumerate(kyty_manifest_variants.STAGES, 1):
            lines.append(f"M {index:x} {stage} code=1")
        result = kyty_manifest_variants.count(self.write("stages.kpm", "\n".join(lines)))
        self.assertEqual(list(result["stages"]), list(kyty_manifest_variants.STAGES))
        self.assertTrue(all(row["programs"] == 1 for row in result["stages"].values()))

    def test_shared_title(self):
        path = self.write("CUSA00001_01.000.000.shared.kpm", MANIFEST)
        self.assertEqual(kyty_manifest_variants.count(path)["title"], "CUSA00001_01.000.000")

    def test_missing_file(self):
        with self.assertRaisesRegex(ValueError, "regular file"):
            kyty_manifest_variants.count(self.folder / "missing.kpm")

    def test_rejects_bad_records(self):
        cases = {
            "version.kpm": "# kyty pipeline manifest v2\n",
            "duplicate_id.kpm": "# kyty pipeline manifest v1\nM a vs code=1\nM a ps code=2\n",
            "duplicate_field.kpm": "# kyty pipeline manifest v1\nM a vs code=1 code=2\n",
            "zero_code.kpm": "# kyty pipeline manifest v1\nM a vs code=0\n",
            "nonhex_code.kpm": "# kyty pipeline manifest v1\nM a vs code=xyz\n",
            "wide_code.kpm": "# kyty pipeline manifest v1\nM a vs code=10000000000000000\n",
            "unknown_stage.kpm": "# kyty pipeline manifest v1\nM a gs code=1\n",
            "missing_code.kpm": "# kyty pipeline manifest v1\nM a vs ud=1\n",
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    kyty_manifest_variants.count(self.write(name, text))

    def test_cli_error_has_no_partial_output(self):
        good = self.write("good.kpm", MANIFEST)
        bad = self.write("bad.kpm", "# kyty pipeline manifest v2\n")
        out = io.StringIO()
        error = io.StringIO()
        with redirect_stderr(error):
            code = kyty_manifest_variants.main([str(good), str(bad)], out)
        self.assertEqual(code, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("kyty_manifest_variants:", error.getvalue())

    def test_cli_subprocess_text_output(self):
        path = self.write("CUSA00001_01.000.000.kpm", MANIFEST)
        completed = subprocess.run(
            [sys.executable, str(Path(kyty_manifest_variants.__file__)), str(path)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0)
        self.assertIn("CUSA00001_01.000.000: 6 modules, 1 pipelines", completed.stdout)
        self.assertIn("vs: 2 programs, 3 modules, max=2", completed.stdout)
        self.assertNotIn("000000000001", completed.stdout)


if __name__ == "__main__":
    unittest.main()
