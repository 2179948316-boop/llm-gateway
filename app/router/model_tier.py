"""
模型层级定义 + 路由选择 + Fallback 链

Tier 1 (light):  deepseek-r1:1.5b   — 简单问答、短对话
Tier 2 (medium): qwen3:4b           — 中等复杂度、代码分析、多轮对话
Tier 3 (heavy):  deepseek-chat      — 复杂推理、架构设计、长文本(云端API)
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

from app.config import get_settings
from app.router.complexity import compute_complexity_score, contains_images

logger = logging.getLogger("gateway.model_tier")


@dataclass
class ModelTier:
    tier: int
    model_name: str
    provider: str  # "ollama" 或 "deepseek_cloud"
    description: str = ""


@dataclass
class RouteResult:
    model_name: str
    provider: str
    tier: int
    complexity_score: int
    reason: str  # 路由原因，用于日志和调试


# 层级定义
def get_tiers() -> dict[int, ModelTier]:
    settings = get_settings()
    return {
        1: ModelTier(
            tier=1,
            model_name=settings.ollama_model_light,
            provider="ollama",
            description="轻量模型 - 简单问答",
        ),
        2: ModelTier(
            tier=2,
            model_name=settings.ollama_model_medium,
            provider="ollama",
            description="中等模型 - 代码分析/多轮对话",
        ),
        3: ModelTier(
            tier=3,
            model_name=settings.deepseek_model,
            provider="deepseek_cloud",
            description="云端模型 - 复杂推理/架构设计",
        ),
    }


# 每个层级的 fallback 链
FALLBACK_CHAINS: dict[int, list[int]] = {
    1: [1, 2, 3],  # Tier1 失败 → 试 Tier2 → 试 Tier3
    2: [2, 3, 1],  # Tier2 失败 → 试 Tier3 → 试 Tier1
    3: [3, 2, 1],  # Tier3 失败 → 试 Tier2 → 试 Tier1
}


def score_to_tier(score: int) -> int:
    """将复杂度分数映射到层级"""
    if score <= 3:
        return 1
    elif score <= 7:
        return 2
    else:
        return 3


def route_request(
    messages: list[dict],
    requested_model: str = "auto",
    force_tier: Optional[int] = None,
) -> RouteResult:
    """
    路由决策入口

    优先级：
    1. 客户端指定具体模型名 → 直接使用
    2. force_tier 强制层级 → 使用该层级
    3. 含图片 → 强制视觉模型
    4. 复杂度评分 → 自动路由
    """
    settings = get_settings()
    tiers = get_tiers()

    # 1. 客户端指定具体模型
    if requested_model and requested_model != "auto":
        # 查找该模型属于哪个 provider
        for tier_info in tiers.values():
            if tier_info.model_name == requested_model:
                return RouteResult(
                    model_name=requested_model,
                    provider=tier_info.provider,
                    tier=tier_info.tier,
                    complexity_score=-1,
                    reason=f"client specified model: {requested_model}",
                )
        # 模型不在已知列表中，尝试作为 Ollama 模型使用
        return RouteResult(
            model_name=requested_model,
            provider="ollama",
            tier=0,
            complexity_score=-1,
            reason=f"client specified unknown model: {requested_model}",
        )

    # 2. 含图片 → 强制视觉模型
    if contains_images(messages):
        return RouteResult(
            model_name=settings.ollama_model_vision,
            provider="ollama",
            tier=0,
            complexity_score=-1,
            reason="vision model forced (images detected)",
        )

    # 3. 复杂度评分
    score = compute_complexity_score(messages)

    # 4. force_tier 覆盖
    if force_tier is not None:
        tier = force_tier
    else:
        tier = score_to_tier(score)

    tier_info = tiers[tier]
    return RouteResult(
        model_name=tier_info.model_name,
        provider=tier_info.provider,
        tier=tier,
        complexity_score=score,
        reason=f"auto-routed: score={score} → tier={tier}({tier_info.model_name})",
    )


def get_fallback_chain(tier: int) -> list[int]:
    """获取指定层级的 fallback 链"""
    return FALLBACK_CHAINS.get(tier, [tier])


def get_all_model_names() -> list[str]:
    """获取所有已注册的模型名"""
    settings = get_settings()
    return [
        "auto",
        settings.ollama_model_light,
        settings.ollama_model_medium,
        settings.ollama_model_vision,
        settings.deepseek_model,
    ]
