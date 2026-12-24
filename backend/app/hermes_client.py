"""Hermes ACP client: a pool of agent processes keyed by app session.

There are no user accounts in MAI-Agent: the unit of context is the app
session id (a UUID string). Each app session maps to one Hermes session
(``hermes_session_id``); the conversation transcript and agent memory live
in Hermes' own session store (``state.db``). A stored session is restored
with ACP ``session/load``, which per the ACP spec replays the prior
transcript back to the client as ``session_update`` notifications. This
replay is internal; the Backend's display history stores only public
messages after Guard. Legacy dialogs can be imported from the replay once.
"""

import asyncio
import logging
import os
import shlex
import sys
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any

from acp import PROTOCOL_VERSION, Client, RequestError, connect_to_agent
from acp.schema import (
    AgentMessageChunk,
    ClientCapabilities,
    Implementation,
    HttpMcpServer,
    RequestPermissionResponse,
    ImageContentBlock,
    TextContentBlock,
    UserMessageChunk,
)

from app.config import get_settings

logger = logging.getLogger(__name__)

_AGENT_ENV_KEYS = {
    "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "HOME", "USER", "LOGNAME",
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "USERPROFILE", "APPDATA",
    "LOCALAPPDATA", "TEMP", "TMP", "TMPDIR", "HERMES_HOME",
    "HERMES_MODEL", "HERMES_BASE_URL", "HERMES_REASONING_EFFORT",
    "OPENAI_API_KEY", "QWEN_API_KEY", "TIRITH_ENABLED",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
}


class HermesUnavailableError(RuntimeError):
    """Raised when the configured Hermes ACP process cannot be used."""


class HermesSessionLoadError(HermesUnavailableError):
    """The agent was unable to load a stored session."""


class HermesSessionMissingError(HermesSessionLoadError):
    """Hermes explicitly reported that the stored session does not exist."""


def _agent_launch(command: list[str], run_as: str | None) -> tuple[list[str], dict[str, str]]:
    # Use an allowlist, not the Backend environment minus a few known keys.
    env = {key: value for key, value in os.environ.items() if key.upper() in _AGENT_ENV_KEYS}
    if not run_as:
        return command, env
    if sys.platform != "linux" or os.geteuid() != 0:
        raise HermesUnavailableError("Cannot switch to the separate OS user for Hermes")
    import pwd

    try:
        user = pwd.getpwnam(run_as)
    except KeyError:
        raise HermesUnavailableError("The separate OS user for Hermes is not installed") from None
    if user.pw_uid == 0 or user.pw_gid == 0:
        raise HermesUnavailableError("Hermes requires an unprivileged OS user and group")
    env.update(HOME=user.pw_dir, HERMES_HOME=str(Path(user.pw_dir) / ".hermes"),
               USER=user.pw_name, LOGNAME=user.pw_name)
    return [
        "/usr/bin/setpriv", f"--reuid={user.pw_uid}", f"--regid={user.pw_gid}",
        "--clear-groups", "--no-new-privs", "--inh-caps=-all", "--ambient-caps=-all",
        "--bounding-set=-all", "--", *command,
    ], env


#: Instruction prepended to the ACP prompt when an image is attached.
#: Without it, the model may try to locate tooling for opening the image
#: instead of analyzing the inline pixels it already received.
IMAGE_INLINE_INSTRUCTION = (
    "К сообщению прикреплено изображение; оно передано тебе inline — пиксели доступны. "
    "Проанализируй изображение непосредственно, не вызывая инструменты и не читая файлы. "
    "Ответь по его содержимому.\n\n"
)


def with_image_instruction(text: str) -> str:
    """Return the prompt text with the inline-image instruction prepended."""
    return IMAGE_INLINE_INSTRUCTION + text


class HermesCallbacks(Client):
    """ACP client callbacks.

    During a prompt turn, assistant text chunks of the current turn are
    collected into ``messages``. While a stored session is being loaded
    (``replaying`` flag), the spec-mandated history replay is collected into
    ``replay`` as merged user/assistant messages. The private replay is read
    by the Backend only to import old public histories through Guard.
    """

    def __init__(self) -> None:
        self.messages: list[str] = []
        self.replay: list[dict[str, str]] = []
        self.replaying = False

    def _append_replay(self, role: str, delta: str) -> None:
        if self.replay and self.replay[-1]["role"] == role:
            self.replay[-1]["content"] += delta
        else:
            self.replay.append({"role": role, "content": delta})

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        if self.replaying:
            if isinstance(update, UserMessageChunk) and isinstance(update.content, TextContentBlock):
                self._append_replay("user", update.content.text)
            elif isinstance(update, AgentMessageChunk) and isinstance(update.content, TextContentBlock):
                self._append_replay("assistant", update.content.text)
            return
        if isinstance(update, AgentMessageChunk) and isinstance(update.content, TextContentBlock):
            self.messages.append(update.content.text)

    async def request_permission(self, session_id: str, tool_call: Any, options: Any, **kwargs: Any):
        return RequestPermissionResponse(outcome={"outcome": "cancelled"})

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise RequestError.method_not_found(method)

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        raise RequestError.method_not_found(method)


@dataclass
class HermesProcess:
    process: asyncio.subprocess.Process
    connection: Any
    callbacks: HermesCallbacks
    session_id: str
    last_used: float = field(default_factory=monotonic)
    #: Internal replay assembled from session/load and completed prompt turns.
    #: The Backend never sends this directly as public history.
    history: list[dict[str, str]] = field(default_factory=list)


@dataclass
class SessionLock:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


class HermesClientManager:
    def __init__(self) -> None:
        self._processes: dict[str, HermesProcess] = {}
        self._locks: dict[str, SessionLock] = {}
        self._starting = 0

    @asynccontextmanager
    async def _session(self, session_id: str):
        entry = self._locks.setdefault(session_id, SessionLock())
        entry.users += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.users -= 1
            if not entry.users:
                del self._locks[session_id]

    async def _stop_process(self, process: asyncio.subprocess.Process, connection: Any) -> None:
        if connection is not None:
            with suppress(Exception):
                await asyncio.wait_for(connection.close(), timeout=2)
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=5)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.wait()

    async def _start(self, session_id: str, hermes_session_id: str | None) -> HermesProcess:
        settings = get_settings()
        if settings.acp_transport != "stdio":
            raise HermesUnavailableError("Only ACP stdio transport is supported")
        try:
            command = shlex.split(settings.hermes_command)
        except ValueError as exc:
            raise HermesUnavailableError("Invalid HERMES_COMMAND") from exc
        if not command:
            raise HermesUnavailableError("HERMES_COMMAND is empty")
        cwd = Path(settings.hermes_cwd).resolve()
        if not cwd.is_dir():
            raise HermesUnavailableError(f"Hermes working directory does not exist: {cwd}")

        if not settings.database_url.startswith("sqlite") and not settings.hermes_run_as:
            raise HermesUnavailableError("PostgreSQL requires a separate OS user for Hermes")
        command, agent_environment = _agent_launch(command, settings.hermes_run_as)
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(cwd),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                # ACP JSON lines can include long tool results and image data.
                limit=50 * 1024 * 1024,
                env=agent_environment,
            )
        except OSError as exc:
            raise HermesUnavailableError("Unable to start Hermes ACP") from exc

        connection = None
        try:
            if process.stdin is None or process.stdout is None:
                raise HermesUnavailableError("Hermes ACP process did not expose stdio pipes")
            callbacks = HermesCallbacks()
            connection = connect_to_agent(
                callbacks, process.stdin, process.stdout, use_unstable_protocol=True
            )
            timeout = settings.acp_startup_timeout_seconds
            await asyncio.wait_for(
                connection.initialize(
                    protocol_version=PROTOCOL_VERSION,
                    client_capabilities=ClientCapabilities(),
                    client_info=Implementation(name="mai-agent-backend", version="0.1.0"),
                ),
                timeout=timeout,
            )
            # The MCP server is exposed without any user context header:
            # MCP/SQL data sources are not bound to profiles.
            mcp_server = HttpMcpServer(
                name="mai-agent",
                url=settings.mcp_public_url,
                headers=[],
                type="http",
            )
            if hermes_session_id is None:
                session = await asyncio.wait_for(
                    connection.new_session(cwd=str(cwd), mcp_servers=[mcp_server]),
                    timeout=timeout,
                )
                hermes_session_id = session.session_id
                history: list[dict[str, str]] = []
            else:
                try:
                    callbacks.replaying = True
                    try:
                        loaded = await asyncio.wait_for(
                            connection.load_session(
                                cwd=str(cwd),
                                session_id=hermes_session_id,
                                mcp_servers=[mcp_server],
                            ),
                            timeout=timeout,
                        )
                    finally:
                        callbacks.replaying = False
                except RequestError as exc:
                    raise HermesSessionLoadError("Hermes rejected the stored session") from exc
                # Hermes returns null for a missing session. ACP SDK 0.9
                # converts it into an empty LoadSessionResponse.
                if loaded is None or not loaded.model_fields_set:
                    raise HermesSessionMissingError("Hermes no longer has the stored session")
                history = list(callbacks.replay)
            return HermesProcess(
                process, connection, callbacks, hermes_session_id, history=history
            )
        except (HermesUnavailableError, asyncio.CancelledError):
            await self._stop_process(process, connection)
            raise
        except Exception as exc:
            await self._stop_process(process, connection)
            detail = (
                "Hermes ACP startup timed out"
                if isinstance(exc, TimeoutError) else "Hermes ACP startup failed"
            )
            raise HermesUnavailableError(detail) from exc

    async def _open(
        self, session_id: str, previous_id: str | None, *, recover: bool = True,
    ) -> HermesProcess:
        entry = self._processes.get(session_id)
        if (entry is not None and entry.process.returncode is None
                and (recover or entry.session_id == previous_id)):
            return entry
        await self._close_unlocked(session_id)
        await self.close_idle()
        if len(self._processes) + self._starting >= get_settings().hermes_max_processes:
            raise HermesUnavailableError("Hermes is busy. Please retry.")
        self._starting += 1
        try:
            try:
                entry = await self._start(session_id, previous_id)
            except HermesSessionLoadError:
                # Only a caller preparing a prompt may recover by opening a
                # different session. That is not a successful history load.
                if not recover:
                    raise
                logger.info("Opening a fresh Hermes session for app session %s", session_id)
                entry = await self._start(session_id, None)
            self._processes[session_id] = entry
            return entry
        finally:
            self._starting -= 1

    async def start_session(self, session_id: str) -> str:
        async with self._session(session_id):
            return (await self._open(session_id, None)).session_id

    async def reset_session(self, session_id: str) -> str:
        """Create a brand-new Hermes session for the app session.

        Used by the Telegram ``/new`` command: the previous live process is
        terminated and a fresh ``new_session`` is opened, so the chat
        continues with a clean context. The old Hermes session itself is not
        deleted — it stays in Hermes' own store (``state.db``); only the
        live binding changes.
        """
        async with self._session(session_id):
            await self._close_unlocked(session_id)
            return (await self._open(session_id, None)).session_id

    async def prompt(
        self,
        session_id: str,
        hermes_session_id: str,
        text: str,
        content_blocks: dict[str, str] | None = None,
    ) -> tuple[str, str]:
        async with self._session(session_id):
            entry = await self._open(session_id, hermes_session_id)
            entry.callbacks.messages.clear()
            prompt_blocks: list[Any] = [TextContentBlock(type="text", text=text)]
            if content_blocks is not None:
                prompt_blocks.append(
                    ImageContentBlock(
                        type="image",
                        data=content_blocks["data"],
                        mime_type=content_blocks["mime_type"],
                    )
                )
            try:
                response = await asyncio.wait_for(
                    entry.connection.prompt(session_id=entry.session_id, prompt=prompt_blocks),
                    timeout=get_settings().acp_prompt_timeout_seconds,
                )
            except asyncio.CancelledError:
                await self._close_unlocked(session_id)
                raise
            except Exception as exc:
                await self._close_unlocked(session_id)
                detail = (
                    "Hermes ACP prompt timed out"
                    if isinstance(exc, TimeoutError) else "Hermes ACP prompt failed"
                )
                raise HermesUnavailableError(detail) from exc
            finally:
                entry.last_used = monotonic()
            if response.stop_reason == "cancelled":
                raise HermesUnavailableError("Hermes ACP prompt was cancelled")
            if response.stop_reason not in ("end_turn", "max_tokens"):
                logger.warning("Hermes ACP prompt stop_reason=%s", response.stop_reason)
            answer = "".join(entry.callbacks.messages).strip()
            if answer:
                entry.history.append({"role": "user", "content": text})
                entry.history.append({"role": "assistant", "content": answer})
            # An empty turn can still have invoked tools. Let the caller show
            # the failure instead of automatically repeating the action.
            return answer, entry.session_id

    async def history(self, session_id: str, hermes_session_id: str | None) -> list[dict[str, str]]:
        """Return the session transcript as captured from Hermes.

        Return the warm transcript for the stored ID, or load it via ACP.
        A rejected load must not be imported as a successfully empty dialog.
        """
        if hermes_session_id is None:
            return []
        async with self._session(session_id):
            try:
                entry = await self._open(session_id, hermes_session_id, recover=False)
            except HermesSessionMissingError:
                return []
            return [dict(item) for item in entry.history]

    async def close_session(self, session_id: str) -> None:
        """Terminate the live Hermes process for a session (if any)."""
        async with self._session(session_id):
            await self._close_unlocked(session_id)

    async def _close_unlocked(self, session_id: str) -> None:
        entry = self._processes.pop(session_id, None)
        if entry is not None:
            await self._stop_process(entry.process, entry.connection)

    async def close_idle(self) -> None:
        deadline = monotonic() - get_settings().hermes_idle_timeout_seconds
        for session_id, entry in list(self._processes.items()):
            if session_id in self._locks or self._processes.get(session_id) is not entry:
                continue
            if entry.process.returncode is not None or entry.last_used <= deadline:
                async with self._session(session_id):
                    await self._close_unlocked(session_id)

    async def reap_idle(self) -> None:
        while True:
            await asyncio.sleep(30)
            await self.close_idle()

    async def close_all(self) -> None:
        for session_id in list(self._processes):
            async with self._session(session_id):
                await self._close_unlocked(session_id)


hermes_manager = HermesClientManager()
