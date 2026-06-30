from pydantic import BaseModel


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "gateway"
    tier: int = 0
    description: str = ""


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelInfo]
