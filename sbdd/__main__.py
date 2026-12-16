"""Package module entrypoint (`python -m sbdd`)."""

import sys

from sbdd.cli.main import main

if __name__ == "__main__":
    sys.exit(main())
