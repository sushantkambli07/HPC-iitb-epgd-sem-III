"""Allow ``python -m cricket_detector <command>``."""

import sys

from cricket_detector.cli import main

if __name__ == "__main__":
    sys.exit(main())
