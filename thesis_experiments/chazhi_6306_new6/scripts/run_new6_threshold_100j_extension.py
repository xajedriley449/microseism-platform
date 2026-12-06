"""Score the 100 J model on the frozen 93-day late-production and stop interval."""

from unittest.mock import patch

import run_new6_strict_d2_extension as extension
import run_new6_strict_d2_threshold_100j as threshold


def main():
    with (
        patch.object(extension, "OUT", threshold.OUT / "extension_93days"),
        patch.object(threshold.spatial, "main", extension.main),
    ):
        threshold.main()


if __name__ == "__main__":
    main()
