"""
规则引擎复杂度评分 — 网关的核心决策逻辑

对请求做多维评分(0-16)，决定路由到哪个模型层级：
  0-3  → Tier 1 (light):  deepseek-r1:1.5b
  4-7  → Tier 2 (medium): qwen3:4b
  8-16 → Tier 3 (heavy):  DeepSeek 云端 API
"""

import re
import logging

logger = logging.getLogger("gateway.complexity")

# 技术/领域关键词
TECH_KEYWORDS = {
    # 中文
    "架构", "优化", "部署", "微服务", "分布式", "性能", "重构", "设计模式",
    "算法", "安全", "加密", "并发", "负载均衡", "数据库", "缓存", "中间件",
    "容器", "编排", "监控", "日志", "链路追踪", "高可用", "容灾",
    # 英文
    "architecture", "optimize", "deploy", "microservice", "distributed",
    "refactor", "algorithm", "concurrency", "load balancing", "database",
    "middleware", "kubernetes", "docker", "scalability", "performance",
}

# 推理/分析关键词
REASONING_KEYWORDS = {
    # 中文
    "分析", "为什么", "比较", "优缺点", "评估", "解释原因", "详细",
    "逐步", "深入", "全面", "系统", "方案", "权衡", "利弊",
    # 英文
    "analyze", "why", "compare", "pros and cons", "evaluate",
    "explain", "step by step", "thorough", "trade-off",
}

# 代码块检测正则
CODE_BLOCK_PATTERN = re.compile(r"```|    \S|    \w")


def extract_last_user_message(messages: list[dict]) -> str:
    """提取最后一条用户消息的文本内容"""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            # 多模态: content 是 list[dict]，拼接 text 部分
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        parts.append(part.get("text", ""))
                return " ".join(parts)
    return ""


def contains_images(messages: list[dict]) -> bool:
    """检测消息中是否包含图片"""
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
        if "images" in msg:
            return True
    return False


def contains_code_blocks(text: str) -> bool:
    """检测文本中是否包含代码块"""
    return bool(CODE_BLOCK_PATTERN.search(text))


def compute_complexity_score(messages: list[dict]) -> int:
    """
    多维评分，返回 0-16 的整数。

    评分维度：
      1. 最后一条用户消息长度
      2. 总上下文窗口大小
      3. 对话轮数
      4. 代码块
      5. 技术关键词密度
      6. 推理/分析关键词
      7. 多模态(图片)
    """
    score = 0
    last_msg = extract_last_user_message(messages)

    # --- 1. 消息长度 ---
    msg_len = len(last_msg)
    if msg_len > 3000:
        score += 4
    elif msg_len > 1000:
        score += 3
    elif msg_len > 300:
        score += 2
    elif msg_len > 100:
        score += 1

    # --- 2. 总上下文大小 ---
    total_chars = 0
    for m in messages:
        c = m.get("content", "")
        if isinstance(c, str):
            total_chars += len(c)
        elif isinstance(c, list):
            total_chars += sum(len(p.get("text", "")) for p in c if isinstance(p, dict))
    if total_chars > 8000:
        score += 2
    elif total_chars > 3000:
        score += 1

    # --- 3. 对话轮数 ---
    turn_count = len(messages)
    if turn_count >= 10:
        score += 3
    elif turn_count >= 6:
        score += 2
    elif turn_count >= 4:
        score += 1

    # --- 4. 代码块 ---
    if contains_code_blocks(last_msg):
        score += 2

    # --- 5. 技术关键词 ---
    lower_msg = last_msg.lower()
    tech_hits = sum(1 for kw in TECH_KEYWORDS if kw in lower_msg)
    if tech_hits >= 3:
        score += 2
    elif tech_hits >= 1:
        score += 1

    # --- 6. 推理关键词 ---
    reasoning_hits = sum(1 for kw in REASONING_KEYWORDS if kw in lower_msg)
    if reasoning_hits >= 2:
        score += 1

    # --- 7. 多模态 ---
    if contains_images(messages):
        score += 1

    result = min(score, 16)
    logger.debug(
        f"Complexity score={result} | msg_len={msg_len} total_chars={total_chars} "
        f"turns={turn_count} tech={tech_hits} reasoning={reasoning_hits} "
        f"images={contains_images(messages)}"
    )
    return result
