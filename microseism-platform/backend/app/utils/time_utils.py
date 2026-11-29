from datetime import datetime

def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s)
