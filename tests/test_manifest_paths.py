import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from utils.paths import manifest_reference, resolve_manifest_reference


class ManifestPathTests(unittest.TestCase):
    def test_reference_survives_moving_checkout(self):
        with TemporaryDirectory() as scratch:
            checkout = Path(scratch) / "original checkout"
            audio = checkout / "data/raw/example.flac"
            audio.parent.mkdir(parents=True)
            audio.touch()
            manifest = checkout / "data/streams/audio.jsonl"
            manifest.parent.mkdir()
            manifest.touch()
            reference = manifest_reference(audio, manifest)
            self.assertEqual(reference, "../raw/example.flac")

            relocated = checkout.rename(Path(scratch) / "relocated checkout")
            location = relocated / "data/streams/audio.jsonl"
            self.assertEqual(Path(resolve_manifest_reference(reference, location)),
                             relocated / "data/raw/example.flac")

    def test_legacy_absolute_and_checkout_relative_references(self):
        with TemporaryDirectory() as scratch:
            audio = Path(scratch) / "example.flac"
            audio.touch()
            manifest = Path(scratch) / "nested/folders/for/streams/audio.jsonl"
            self.assertEqual(resolve_manifest_reference(audio, manifest), str(audio))
            relative = os.path.relpath(audio)
            self.assertEqual(resolve_manifest_reference(relative, manifest), relative)


if __name__ == "__main__":
    unittest.main()
