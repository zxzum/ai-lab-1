import asyncpg

from app.config import Settings


async def create_pool(settings: Settings) -> asyncpg.Pool:
    # Небольшого пула достаточно для учебной ВМ. Таблицы добавляют студенты.
    pool = await asyncpg.create_pool(
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
        min_size=1,
        max_size=5,
        timeout=5,
        command_timeout=5,
    )
    try:
        await pool.fetchval("SELECT 1", timeout=3)
    except BaseException:
        await pool.close()
        raise
    return pool


async def init_db(pool: asyncpg.Pool) -> None:
    """Создает необходимые таблицы и индексы в PostgreSQL при запуске."""
    async with pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_settings (
                user_id BIGINT PRIMARY KEY,
                mode VARCHAR(32) NOT NULL DEFAULT 'study',
                temperature REAL NOT NULL DEFAULT 0.7,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS dialog_messages (
                id BIGSERIAL PRIMARY KEY,
                user_id BIGINT NOT NULL,
                role VARCHAR(16) NOT NULL,
                content TEXT NOT NULL,
                mode VARCHAR(32) NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_dialog_messages_user_mode_created
                ON dialog_messages (user_id, mode, created_at ASC);

            ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS timezone VARCHAR(64);

            CREATE TABLE IF NOT EXISTS reminders (
                id BIGSERIAL PRIMARY KEY,
                owner_id BIGINT NOT NULL,
                text TEXT NOT NULL,
                remind_at TIMESTAMPTZ NOT NULL,
                timezone VARCHAR(64) NOT NULL,
                idempotency_key VARCHAR(64) NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (owner_id, idempotency_key)
            );

            -- Подготовленное действие, ожидающее подтверждения. UNIQUE (user_id, update_id)
            -- не даёт повторной доставке одного Telegram update создать вторую операцию.
            CREATE TABLE IF NOT EXISTS pending_actions (
                id VARCHAR(32) PRIMARY KEY,
                user_id BIGINT NOT NULL,
                update_id BIGINT NOT NULL,
                request_id VARCHAR(16) NOT NULL,
                tool_name VARCHAR(64) NOT NULL,
                arguments JSONB NOT NULL,
                timezone VARCHAR(64) NOT NULL,
                status VARCHAR(16) NOT NULL DEFAULT 'pending',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                expires_at TIMESTAMPTZ NOT NULL,
                UNIQUE (user_id, update_id)
            );

            CREATE TABLE IF NOT EXISTS agent_audit (
                id BIGSERIAL PRIMARY KEY,
                user_id BIGINT NOT NULL,
                request_id VARCHAR(16) NOT NULL,
                action VARCHAR(16) NOT NULL,
                tool_name VARCHAR(64),
                args_summary TEXT NOT NULL DEFAULT '',
                validation VARCHAR(16) NOT NULL,
                execution VARCHAR(24) NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                duration_ms INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );

            CREATE INDEX IF NOT EXISTS idx_agent_audit_user_id ON agent_audit (user_id, id DESC);

            -- Лаба 3. Настройки уведомлений. destination_chat_id берётся только из update
            -- личного чата и хранится отдельно от user_id (id пользователя).
            ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS destination_chat_id BIGINT;
            ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS city_name VARCHAR(100);
            ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS city_country VARCHAR(100);
            ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS city_region VARCHAR(100);
            ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS city_lat DOUBLE PRECISION;
            ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS city_lon DOUBLE PRECISION;
            ALTER TABLE user_settings
                ADD COLUMN IF NOT EXISTS briefing_enabled BOOLEAN NOT NULL DEFAULT FALSE;
            ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS briefing_consent_at TIMESTAMPTZ;

            -- Исходящие уведомления. UNIQUE (event_key) даёт одно задание на одно событие
            -- при повторной и конкурентной подготовке. Состояния: pending -> sent | failed |
            -- missed | cancelled.
            CREATE TABLE IF NOT EXISTS outbox (
                id BIGSERIAL PRIMARY KEY,
                event_key VARCHAR(80) NOT NULL UNIQUE,
                kind VARCHAR(24) NOT NULL,
                user_id BIGINT NOT NULL,
                chat_id BIGINT NOT NULL,
                body TEXT NOT NULL DEFAULT '',
                due_at TIMESTAMPTZ NOT NULL,
                status VARCHAR(16) NOT NULL DEFAULT 'pending',
                attempts INTEGER NOT NULL DEFAULT 0,
                next_attempt_at TIMESTAMPTZ NOT NULL,
                last_error VARCHAR(100),
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                sent_at TIMESTAMPTZ
            );

            CREATE INDEX IF NOT EXISTS idx_outbox_due ON outbox (next_attempt_at)
                WHERE status = 'pending';

            -- Трассировка: трасса = одна операция, этап (span) = один её шаг.
            -- Тексты сообщений, промпты и секреты сюда не пишутся.
            CREATE TABLE IF NOT EXISTS traces (
                trace_id UUID PRIMARY KEY,
                request_id UUID NOT NULL,
                user_id BIGINT NOT NULL,
                kind VARCHAR(24) NOT NULL,
                status VARCHAR(16) NOT NULL DEFAULT 'running',
                started_at TIMESTAMPTZ NOT NULL,
                finished_at TIMESTAMPTZ
            );

            CREATE INDEX IF NOT EXISTS idx_traces_user ON traces (user_id, started_at DESC);

            CREATE TABLE IF NOT EXISTS trace_spans (
                span_id UUID PRIMARY KEY,
                trace_id UUID NOT NULL REFERENCES traces (trace_id) ON DELETE CASCADE,
                parent_span_id UUID,
                component VARCHAR(24) NOT NULL,
                operation VARCHAR(64) NOT NULL,
                status VARCHAR(16) NOT NULL,
                started_at TIMESTAMPTZ NOT NULL,
                finished_at TIMESTAMPTZ NOT NULL,
                tool_name VARCHAR(64),
                model_name VARCHAR(100),
                input_tokens INTEGER,
                output_tokens INTEGER,
                error_code VARCHAR(64)
            );

            CREATE INDEX IF NOT EXISTS idx_trace_spans_trace ON trace_spans (trace_id);
            """
        )
