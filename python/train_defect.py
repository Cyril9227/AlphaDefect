"""Defect combat-curriculum training entry point: python -I train_defect.py [--option value ...]; options in sts2rl/config.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sts2rl.train import main  # noqa: E402

if __name__ == "__main__":
    main()
