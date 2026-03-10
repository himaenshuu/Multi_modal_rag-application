import pytest
import os
import sys

# Add apps/api to PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.security import create_access_token


@pytest.fixture
def auth_token() -> str:
    return create_access_token(
        subject="test-user-id-1234",
        extra_claims={
            "email": "test@vortex.local",
            "name": "Test User",
            "provider": "google"
        }
    )


@pytest.fixture
def auth_headers(auth_token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {auth_token}"}
