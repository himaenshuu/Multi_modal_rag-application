import pytest
from fastapi import HTTPException
from core.security import create_access_token, decode_jwt_token


def test_create_and_decode_jwt_token():
    user_id = "usr-abc-123"
    token = create_access_token(
        subject=user_id,
        extra_claims={"email": "alice@vortex.ai", "name": "Alice"}
    )
    assert isinstance(token, str)
    assert len(token) > 20

    payload = decode_jwt_token(token)
    assert payload["sub"] == user_id
    assert payload["email"] == "alice@vortex.ai"
    assert payload["name"] == "Alice"
    assert "exp" in payload


def test_decode_invalid_jwt_token():
    with pytest.raises(HTTPException) as exc_info:
        decode_jwt_token("invalid.jwt.token.here")
    assert exc_info.value.status_code == 401
