from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from config import settings
from core.database import engine
from models.base import Base
from services.qdrant import init_qdrant_collection
from core.redis import close_redis_client
from routers import auth, documents, query, jobs, health


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Initialize Database Tables & Vector Collection
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    
    init_qdrant_collection()
    yield
    # Shutdown: Close connection pools
    await close_redis_client()
    await engine.dispose()


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Vortex AI — Enterprise Multimodal Agentic RAG Platform",
    contact={
        "name": "Himanshu Raj",
        "url": "https://github.com/himaenshuu",
    },
    license_info={
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT",
    },
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    docs_url=f"{settings.API_V1_STR}/docs",
    redoc_url=f"{settings.API_V1_STR}/redoc",
    lifespan=lifespan,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(health.router)
app.include_router(auth.router, prefix=settings.API_V1_STR)
app.include_router(documents.router, prefix=settings.API_V1_STR)
app.include_router(query.router, prefix=settings.API_V1_STR)
app.include_router(jobs.router, prefix=settings.API_V1_STR)


if __name__ == "__main__":
    import os
    import uvicorn
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=True)  # nosec B104
