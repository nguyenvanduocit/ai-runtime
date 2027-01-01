"""A running engine maps the files that tools/model_files.py installs."""
import mmap
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
import model_files

OLD = b"old" * 10000


class InstallTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source, self.target = self.folder / "source", self.folder / "target"
        self.source.write_bytes(b"new")
        self.target.write_bytes(OLD)

    def names(self):
        return sorted(path.name for path in self.folder.iterdir())

    def test_a_mapping_keeps_the_old_file(self):
        with self.target.open("rb") as file:
            with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
                try:
                    model_files.install(self.source, self.target)
                except PermissionError:
                    # Windows does not replace a mapped file.
                    self.assertEqual(os.name, "nt")
                self.assertEqual(mapped[:], OLD)
        model_files.install(self.source, self.target)
        self.assertEqual(self.target.read_bytes(), b"new")
        self.assertEqual(self.names(), ["source", "target"])

    def test_a_failed_copy_keeps_the_old_file(self):
        def half(_, part):
            Path(part).write_bytes(b"n")
            raise OSError("disk full")

        with mock.patch("shutil.copy", half), self.assertRaises(OSError):
            model_files.install(self.source, self.target)
        self.assertEqual(self.target.read_bytes(), OLD)
        self.assertEqual(self.names(), ["source", "target"])

    def test_an_identical_file_is_left_alone(self):
        self.target.write_bytes(b"new")
        with mock.patch("os.replace") as replace:
            model_files.install(self.source, self.target)
        replace.assert_not_called()


if __name__ == "__main__":
    unittest.main()
