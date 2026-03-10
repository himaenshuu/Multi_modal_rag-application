import os
import io
import tempfile
from config import settings


def get_s3_client():
    if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
        try:
            import boto3
            return boto3.client(
                "s3",
                aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
                region_name=settings.AWS_REGION,
            )
        except ImportError:
            return None
    return None


def generate_presigned_upload_url(s3_key: str, mime_type: str, expires_in: int = 300) -> str:
    s3_client = get_s3_client()
    if s3_client:
        try:
            url = s3_client.generate_presigned_url(
                ClientMethod="put_object",
                Params={
                    "Bucket": settings.S3_BUCKET_NAME,
                    "Key": s3_key,
                    "ContentType": mime_type,
                },
                ExpiresIn=expires_in,
            )
            return url
        except ClientError as e:
            raise RuntimeError(f"Failed to generate AWS S3 presigned URL: {str(e)}")
    
    # Dev fallback URL pointing to API local upload mock
    return f"{settings.API_V1_STR}/documents/dev-upload?key={s3_key}"


def download_file_bytes(s3_key: str) -> bytes:
    s3_client = get_s3_client()
    if s3_client:
        try:
            buffer = io.BytesIO()
            s3_client.download_fileobj(settings.S3_BUCKET_NAME, s3_key, buffer)
            return buffer.getvalue()
        except ClientError as e:
            raise RuntimeError(f"Failed to download object from S3 ({s3_key}): {str(e)}")
    
    # Dev local storage fallback
    local_path = os.path.join(tempfile.gettempdir(), "vortex_uploads", s3_key)
    if os.path.exists(local_path):
        with open(local_path, "rb") as f:
            return f.read()
    
    raise FileNotFoundError(f"File with key {s3_key} not found in S3 or local storage.")


def save_local_file_bytes(s3_key: str, data: bytes) -> None:
    local_path = os.path.join(tempfile.gettempdir(), "vortex_uploads", s3_key)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    with open(local_path, "wb") as f:
        f.write(data)

