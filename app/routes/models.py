import time

from fastapi import APIRouter

from app.schemas.models import ModelInfo, ModelList
from app.router.model_tier import get_tiers

router = APIRouter()


@router.get("/v1/models")
async def list_models():
    """列出网关支持的所有模型（OpenAI 兼容）"""
    tiers = get_tiers()
    models = []

    # auto 路由
    models.append(ModelInfo(
        id="auto",
        owned_by="gateway",
        tier=0,
        description="自动路由 - 根据复杂度选择最佳模型",
    ))

    # 各层级模型
    for tier_num, tier_info in tiers.items():
        models.append(ModelInfo(
            id=tier_info.model_name,
            owned_by=tier_info.provider,
            tier=tier_num,
            description=tier_info.description,
        ))

    # 视觉模型（特殊模型）
    from app.config import get_settings
    settings = get_settings()
    models.append(ModelInfo(
        id=settings.ollama_model_vision,
        owned_by="ollama",
        tier=0,
        description="视觉模型 - 图片理解（自动检测图片时启用）",
    ))

    return ModelList(data=models).model_dump()
