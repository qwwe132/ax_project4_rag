from pydantic_settings import BaseSettings, SettingsConfigDict


class RagSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    openai_api_key: str
    database_url: str
    model_name: str = "gpt-6-luna"
    reasoning_effort: str = "low"
    embedding_model: str = "text-embedding-3-small"
    pgvector_collection_name: str = "project4"


settings = RagSettings()
