"""Evaluation entry point: python -I evaluate_defect.py --checkpoint ... or --random; options in sts2rl/evaluate.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sts2rl.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main()
