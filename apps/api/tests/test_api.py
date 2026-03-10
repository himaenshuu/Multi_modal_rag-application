from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "Vortex AI API"


def test_unauthorized_access():
    response = client.get("/api/documents")
    assert response.status_code == 401


def test_dev_token_endpoint():
    response = client.get("/api/auth/dev-token?email=user@vortex.ai")
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
