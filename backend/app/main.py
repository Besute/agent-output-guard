import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from fastapi import FastAPI, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.config import get_settings
from app.db import engine
from app.hermes_client import hermes_manager
from app.incident_dispatch import run_incident_dispatch
from app.mcp_tools import mcp
from app.routers import chat
from app.telegram_service import telegram_service

# uvicorn's default logging config covers only "uvicorn*" loggers; without an
# explicit root handler the app's INFO logs (Telegram polling, agent calls)
# are silently dropped. basicConfig is a no-op when handlers already exist.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

settings = get_settings()
mcp_app = mcp.http_app()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.app_env == "test":
        yield
        return
    async with mcp_app.lifespan(app):
        await telegram_service.start()
        reaper = asyncio.create_task(hermes_manager.reap_idle(), name="mai-agent-hermes-reaper")
        incident_dispatch = asyncio.create_task(run_incident_dispatch(), name="mai-agent-incident-dispatch")
        try:
            yield
        finally:
            await telegram_service.stop()
            reaper.cancel()
            incident_dispatch.cancel()
            with suppress(asyncio.CancelledError):
                await reaper
            with suppress(asyncio.CancelledError):
                await incident_dispatch
            await hermes_manager.close_all()


app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.include_router(chat.router)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready", tags=["system"])
def readiness() -> dict[str, str]:
    migrations = ScriptDirectory(str(Path(__file__).resolve().parents[1] / "alembic"))
    expected = set(migrations.get_heads())
    try:
        with engine.connect() as connection:
            current = set(MigrationContext.configure(connection).get_current_heads())
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Database is unavailable") from exc
    if current != expected:
        raise HTTPException(status_code=503, detail="Database migrations are pending")
    return {"status": "ready"}


try:
    app.mount("/", mcp_app)
except AttributeError:
    # FastMCP versions without HTTP mounting can still run the registered tools separately.
    pass
