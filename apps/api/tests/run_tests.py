import unittest
import sys
import os

# Add apps/api to PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
os.environ["REDIS_URL"] = "redis://localhost:6379/0"

from core.security import create_access_token, decode_jwt_token
from services.chunker import split_text_recursive, parse_and_chunk_code, parse_and_chunk_raw_text


class TestSecurity(unittest.TestCase):
    def test_create_and_decode_jwt_token(self):
        user_id = "usr-test-123"
        token = create_access_token(
            subject=user_id,
            extra_claims={"email": "alice@vortex.ai", "name": "Alice"}
        )
        self.assertIsInstance(token, str)
        self.assertGreater(len(token), 20)

        payload = decode_jwt_token(token)
        self.assertEqual(payload["sub"], user_id)
        self.assertEqual(payload["email"], "alice@vortex.ai")
        self.assertEqual(payload["name"], "Alice")
        self.assertIn("exp", payload)


class TestChunker(unittest.TestCase):
    def test_split_text_recursive(self):
        sample_text = "Paragraph 1 is here.\n\nParagraph 2 is right here.\n\nParagraph 3 is also here."
        chunks = split_text_recursive(sample_text, chunk_size=30, chunk_overlap=5)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(any("Paragraph 1" in c for c in chunks))

    def test_parse_and_chunk_code(self):
        code_text = (
            "def process_data(x: int) -> int:\n"
            "    return x * 2\n\n"
            "class ModelPipeline:\n"
            "    def run(self):\n"
            "        pass\n"
        )
        chunks = parse_and_chunk_code(code_text.encode("utf-8"), "pipeline.py")
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["modality"], "code")
        self.assertEqual(chunks[0]["file_path"], "pipeline.py")

    def test_parse_and_chunk_raw_text(self):
        text = "Hello world! This is a simple document test."
        chunks = parse_and_chunk_raw_text(text, "test.txt", "pdf")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["content"], text)
        self.assertEqual(chunks[0]["source_title"], "test.txt")


class TestAPI(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from main import app
        self.client = TestClient(app)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["service"], "Vortex AI API")

    def test_unauthorized_documents(self):
        response = self.client.get("/api/documents")
        self.assertEqual(response.status_code, 401)

    def test_dev_token_generation(self):
        response = self.client.get("/api/auth/dev-token?email=test@vortex.ai")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("access_token", data)
        self.assertEqual(data["token_type"], "bearer")


if __name__ == "__main__":
    unittest.main(verbosity=2)
