"""Minimal reviewer entry point that delegates to the existing public CLIs."""

import sys


if __name__ == "__main__":
    if len(sys.argv) == 1:
        from scripts.benchmarks.validate_main_table_framework import main
    else:
        from scripts.run_harness_sequence import main

    main()
