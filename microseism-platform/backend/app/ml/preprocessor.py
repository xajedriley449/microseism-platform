def transform(batch: list[dict]) -> list[list[float]]:
    return [[d.get("energy",0), d.get("magnitude",0), d.get("x",0), d.get("y",0), d.get("z",0)] for d in batch]
