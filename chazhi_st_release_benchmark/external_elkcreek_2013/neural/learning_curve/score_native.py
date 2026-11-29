"""Score frozen learning-curve checkpoints with the stable Windows CPU backend."""

import sys

from learning_curve import main, torch


if __name__ == "__main__":
    torch.backends.mkldnn.enabled = False
    torch.set_num_interop_threads(1)
    sys.argv = [sys.argv[0], "score"]
    main()
