from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "TalkToDoc Agent"
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    database_url: str = "postgresql+psycopg://postgres:postgres@127.0.0.1:5432/talktodoc"

    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    agent_model: str = "gpt-4.1-mini"

    cohere_api_key: str = ""
    cohere_rerank_model: str = "rerank-v4.0-fast"
    rerank_enabled: bool = True
    vector_top_k: int = 10
    final_top_k: int = 3
    slack_webhook_url: str = ""
    slack_enabled: bool = False
    slack_default_channel_name: str = "document-agent-updates"
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()