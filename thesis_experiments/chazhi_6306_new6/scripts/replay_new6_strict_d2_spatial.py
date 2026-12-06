"""Replay the verified run without changing its hashed training entry point."""

import json

import run_new6_strict_d2_spatial as spatial


def main():
    original_context = spatial.make_context

    def json_context():
        context, metadata = original_context()
        # JSON writes the mining feature-order tuple as a list.
        return context, json.loads(json.dumps(metadata, allow_nan=False))

    spatial.make_context = json_context
    try:
        spatial.main()
    finally:
        spatial.make_context = original_context


if __name__ == "__main__":
    main()
