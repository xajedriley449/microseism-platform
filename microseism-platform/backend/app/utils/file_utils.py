from pathlib import Path

def save_bytes(base: Path, filename: str, content: bytes) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    p = base / filename
    p.write_bytes(content)
    return p
