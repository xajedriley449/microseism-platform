from datetime import timedelta, datetime
import secrets

def create_access_token(sub: str, expires_delta: timedelta | None = None) -> str:
    # 简化实现，实际可换JWT
    token = secrets.token_urlsafe(32)
    return token
