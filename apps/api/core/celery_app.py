from config import settings

try:
    from celery import Celery

    celery_app = Celery(
        "vortex_worker",
        broker=settings.CELERY_BROKER_URL,
        backend=settings.CELERY_RESULT_BACKEND,
        include=["agents.ingestion"]
    )

    celery_app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        timezone="UTC",
        enable_utc=True,
        task_track_started=True,
        task_time_limit=300,
        task_soft_time_limit=240,
        worker_prefetch_multiplier=1,
        worker_max_tasks_per_child=50,
    )
except ImportError:
    class MockCeleryTask:
        def __init__(self, fn):
            self.fn = fn
            self.id = "mock-task-id"

        def delay(self, *args, **kwargs):
            return self

    class MockCeleryApp:
        def task(self, *args, **kwargs):
            def decorator(fn):
                return MockCeleryTask(fn)
            return decorator

    celery_app = MockCeleryApp()
