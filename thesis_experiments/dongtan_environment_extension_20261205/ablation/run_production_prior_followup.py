"""Apply the same validation-only donor correction to the production ablation."""

from unittest.mock import patch

import run_front_prior_interaction as experiment


if __name__ == "__main__":
    with (
        patch.object(experiment, "MODELS", ("full", "no_production")),
        patch.object(experiment, "OUT", experiment.HERE / "production_prior_followup"),
    ):
        experiment.main()
