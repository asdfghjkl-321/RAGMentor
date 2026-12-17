"""Run the four P1 configurations on the frozen full test set."""

import sys

from run_experiments import main


if __name__ == "__main__":
    main([
        "--knowledge", "full", "--test-set", "full", "--run-name", "p1-full3219",
        "--configs", "no_rag", "hybrid_top1", "hybrid_top4", "hybrid_selected",
        *sys.argv[1:],
    ])
