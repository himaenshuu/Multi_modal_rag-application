import json
from typing import AsyncGenerator, Any
from config import settings

_redis_client = None


async def get_redis_client():
    global _redis_client
    if _redis_client is None:
        try:
            import redis.asyncio as aioredis
            _redis_client = aioredis.from_url(
                settings.REDIS_URL,
                encoding="utf-8",
                decode_responses=True
            )
        except (ImportError, Exception):
            return None
    return _redis_client


async def close_redis_client() -> None:
    global _redis_client
    if _redis_client is not None:
        try:
            await _redis_client.close()
        except Exception:
            pass
        _redis_client = None


async def publish_stream_event(stream_key: str, event_type: str, data: dict[str, Any]) -> str:
    client = await get_redis_client()
    payload = {
        "type": event_type,
        "data": json.dumps(data)
    }
    msg_id = await client.xadd(stream_key, payload, maxlen=1000)
    return msg_id


async def stream_events(stream_key: str, start_id: str = "$") -> AsyncGenerator[dict[str, Any], None]:
    client = await get_redis_client()
    last_id = start_id
    
    while True:
        try:
            streams = await client.xread({stream_key: last_id}, count=10, block=2000)
            if not streams:
                # Keep-alive heartbeat
                yield {"type": "ping", "data": {}}
                continue
            
            for _, messages in streams:
                for msg_id, msg_data in messages:
                    last_id = msg_id
                    event_type = msg_data.get("type", "message")
                    raw_data = msg_data.get("data", "{}")
                    try:
                        parsed_data = json.loads(raw_data)
                    except Exception:
                        parsed_data = {"raw": raw_data}
                    
                    yield {
                        "id": msg_id,
                        "type": event_type,
                        "data": parsed_data
                    }
                    
                    if event_type in ("done", "error", "complete"):
                        return
        except aioredis.ConnectionError:
            break
        except Exception:
            break
