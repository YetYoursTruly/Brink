import json
import tempfile
import unittest
from pathlib import Path

from brink import parse_args
from train import load_examples


class BrinkArgumentsTests(unittest.TestCase):
    def test_cpu_is_the_safe_default_and_timing_is_opt_in(self):
        args = parse_args(["hello"])
        self.assertEqual(args.device, "cpu")
        self.assertFalse(args.timing)

    def test_timing_and_cuda_are_explicit_options(self):
        args = parse_args(["--device", "cuda", "--timing", "hello"])
        self.assertEqual(args.device, "cuda")
        self.assertTrue(args.timing)


class TrainingDataTests(unittest.TestCase):
    def test_load_examples_rejects_non_assistant_final_message(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            path.write_text(
                json.dumps({"messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hi"},
                    {"role": "user", "content": "again"},
                ]}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "final message must be from assistant"):
                load_examples(path)


if __name__ == "__main__":
    unittest.main()
