"""Read archived reference CSV scores as floats before paired comparison."""

import sys

import equal_updates
from learning_curve import METRICS, paired_intervals


def typed_pairs(test, candidate, references):
    typed = {name: [{**row, **{metric: float(row[metric]) for metric in METRICS}} for row in rows]
             for name, rows in references.items()}
    return paired_intervals(test, candidate, typed)


if __name__ == "__main__":
    equal_updates.paired_intervals = typed_pairs
    sys.argv = [sys.argv[0], "score"]
    equal_updates.main()
