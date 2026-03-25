from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.config import settings
from src.engine.database import init_db
from src.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(router)