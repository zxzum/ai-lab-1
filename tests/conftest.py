"""Общие фикстуры: временный PostgreSQL в Docker для интеграционных тестов."""

import asyncio
import json
import os
import secrets
import socket
import time

import asyncpg
import pytest

from app.config import Settings
from scripts.common import CommandError, run_command


def _local_database(port: int):
    """Запасной вариант без Docker: TEST_PG_PORT указывает на уже запущенный PostgreSQL
    с пользователем и БД `bot`. Перед каждым тестом схема очищается."""
    settings = Settings(
        bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk",
        postgres_password=os.environ.get("TEST_PG_PASSWORD", "x"),
        postgres_port=port,
    )

    async def reset():
        conn = await asyncpg.connect(
            host="127.0.0.1", port=port, user="bot", database="bot",
            password=settings.postgres_password,
        )  # fmt: skip
        try:
            await conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
        finally:
            await conn.close()

    asyncio.run(reset())
    return settings


@pytest.fixture
def database():
    if os.environ.get("TEST_PG_PORT"):
        yield _local_database(int(os.environ["TEST_PG_PORT"])), None, None, "local"
        return
    name = "itmo-test-" + secrets.token_hex(6)
    volume = name + "-data"
    password = secrets.token_urlsafe(24)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    def docker(*args):
        return run_command(["docker", *args], label="Интеграционный Docker-тест", timeout=180)

    def wait_until_ready():
        deadline = time.monotonic() + 60
        while True:
            try:
                docker("exec", name, "pg_isready", "-h", "127.0.0.1", "-U", "bot", "-d", "bot")
                return
            except CommandError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)

    docker("info")
    docker("volume", "create", volume)
    try:
        docker(
            "run",
            "-d",
            "--name",
            name,
            "-p",
            f"127.0.0.1:{port}:5432",
            "-e",
            "POSTGRES_DB=bot",
            "-e",
            "POSTGRES_USER=bot",
            "-e",
            f"POSTGRES_PASSWORD={password}",
            "--mount",
            f"type=volume,source={volume},target=/var/lib/postgresql/data",
            "postgres:16-bookworm",
        )
        info = json.loads(docker("inspect", name))[0]
        assert int(info["NetworkSettings"]["Ports"]["5432/tcp"][0]["HostPort"]) == port
        wait_until_ready()
        yield (
            Settings(
                bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk",
                postgres_password=password,
                postgres_port=port,
            ),
            docker,
            wait_until_ready,
            name,
        )
    finally:
        try:
            docker("rm", "-f", name)
        finally:
            docker("volume", "rm", volume)
