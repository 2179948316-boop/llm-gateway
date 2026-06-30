"""
测试复杂度评分器 — app/router/complexity.py

纯函数测试，无需 mock 外部依赖。
"""
import pytest

from app.router.complexity import (
    compute_complexity_score,
    extract_last_user_message,
    contains_images,
    contains_code_blocks,
)


# ============================================================
# 辅助函数测试
# ============================================================


class TestExtractLastUserMessage:
    def test_single_user_message(self):
        msgs = [{"role": "user", "content": "hello"}]
        assert extract_last_user_message(msgs) == "hello"

    def test_skips_assistant_messages(self):
        msgs = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "last question"},
        ]
        assert extract_last_user_message(msgs) == "last question"

    def test_multimodal_content(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this"},
                    {"type": "image_url", "image_url": {"url": "http://x"}},
                ],
            }
        ]
        assert extract_last_user_message(msgs) == "describe this"

    def test_empty_messages(self):
        assert extract_last_user_message([]) == ""

    def test_no_user_message(self):
        msgs = [{"role": "assistant", "content": "hi"}]
        assert extract_last_user_message(msgs) == ""


class TestContainsImages:
    def test_image_url_in_content_list(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "http://x"}},
                ],
            }
        ]
        assert contains_images(msgs) is True

    def test_images_key(self):
        msgs = [{"role": "user", "content": "hi", "images": ["base64data"]}]
        assert contains_images(msgs) is True

    def test_no_images(self):
        msgs = [{"role": "user", "content": "hello"}]
        assert contains_images(msgs) is False


class TestContainsCodeBlocks:
    def test_triple_backtick(self):
        assert contains_code_blocks("look: ```python\nprint('hi')\n```") is True

    def test_four_space_indent(self):
        assert contains_code_blocks("    print('hi')") is True

    def test_no_code(self):
        assert contains_code_blocks("just normal text") is False


# ============================================================
# compute_complexity_score 各维度测试
# ============================================================


class TestMessageLength:
    """维度1: 最后一条用户消息长度"""

    def test_short_message_zero(self):
        msgs = [{"role": "user", "content": "hi"}]
        assert compute_complexity_score(msgs) == 0

    def test_medium_100_chars(self):
        msgs = [{"role": "user", "content": "a" * 150}]
        score = compute_complexity_score(msgs)
        assert score >= 1  # +1 for length

    def test_long_300_chars(self):
        msgs = [{"role": "user", "content": "a" * 500}]
        score = compute_complexity_score(msgs)
        assert score >= 2  # +2 for length

    def test_very_long_3000_chars(self):
        msgs = [{"role": "user", "content": "a" * 3500}]
        score = compute_complexity_score(msgs)
        assert score >= 4  # +4 for length


class TestTotalContextSize:
    """维度2: 总上下文大小"""

    def test_small_context(self):
        msgs = [{"role": "user", "content": "hi"}]
        assert compute_complexity_score(msgs) == 0

    def test_medium_context(self):
        msgs = [
            {"role": "user", "content": "a" * 1500},
            {"role": "assistant", "content": "b" * 1500},
            {"role": "user", "content": "c" * 100},
        ]
        score = compute_complexity_score(msgs)
        assert score >= 1  # +1 for context size

    def test_large_context(self):
        msgs = [
            {"role": "user", "content": "a" * 4000},
            {"role": "assistant", "content": "b" * 4000},
            {"role": "user", "content": "c" * 500},
        ]
        score = compute_complexity_score(msgs)
        assert score >= 2  # +2 for context size


class TestTurnCount:
    """维度3: 对话轮数"""

    def test_few_turns(self):
        msgs = [{"role": "user", "content": "hi"}]
        # 1 turn → +0
        score = compute_complexity_score(msgs)
        assert score == 0

    def test_four_turns(self):
        msgs = [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": "d"},
        ]
        # 4 messages → +1
        score = compute_complexity_score(msgs)
        assert score >= 1

    def test_six_turns(self):
        msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}] * 3
        # 6 messages → +2
        score = compute_complexity_score(msgs)
        assert score >= 2

    def test_ten_turns(self):
        msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}] * 5
        # 10 messages → +3
        score = compute_complexity_score(msgs)
        assert score >= 3


class TestCodeBlocks:
    """维度4: 代码块"""

    def test_with_code_block(self):
        msgs = [{"role": "user", "content": "fix this: ```python\nprint('hi')\n```"}]
        score = compute_complexity_score(msgs)
        assert score >= 2  # +2 for code blocks

    def test_without_code_block(self):
        msgs = [{"role": "user", "content": "no code here"}]
        assert compute_complexity_score(msgs) == 0


class TestTechKeywords:
    """维度5: 技术关键词"""

    def test_no_tech_keywords(self):
        msgs = [{"role": "user", "content": "hello world"}]
        assert compute_complexity_score(msgs) == 0

    def test_one_tech_keyword(self):
        msgs = [{"role": "user", "content": "how to deploy my app?"}]
        score = compute_complexity_score(msgs)
        assert score >= 1  # +1 for 1 tech keyword

    def test_three_tech_keywords(self):
        msgs = [
            {
                "role": "user",
                "content": "explain microservice architecture with docker and kubernetes",
            }
        ]
        score = compute_complexity_score(msgs)
        assert score >= 2  # +2 for 3+ tech keywords

    def test_chinese_tech_keywords(self):
        msgs = [{"role": "user", "content": "请解释微服务架构和分布式系统"}]
        score = compute_complexity_score(msgs)
        assert score >= 2  # 微服务, 架构, 分布式 → at least 2 hits


class TestReasoningKeywords:
    """维度6: 推理关键词"""

    def test_no_reasoning_keywords(self):
        msgs = [{"role": "user", "content": "write hello world"}]
        assert compute_complexity_score(msgs) == 0

    def test_two_reasoning_keywords(self):
        msgs = [{"role": "user", "content": "analyze and compare these two approaches"}]
        score = compute_complexity_score(msgs)
        assert score >= 1  # +1 for 2+ reasoning keywords


class TestMultimodal:
    """维度7: 多模态(图片)"""

    def test_with_image(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image_url", "image_url": {"url": "http://img"}},
                ],
            }
        ]
        score = compute_complexity_score(msgs)
        assert score >= 1  # +1 for image


# ============================================================
# 集成 / 边界测试
# ============================================================


class TestIntegration:
    def test_minimal_message_score_zero(self):
        msgs = [{"role": "user", "content": "hi"}]
        assert compute_complexity_score(msgs) == 0

    def test_score_capped_at_max(self):
        # 构造一个所有维度都拉满的请求
        # 理论最大值: 4(len)+2(ctx)+3(turns)+2(code)+2(tech)+1(reasoning)+1(image)=15
        long_code_text = (
            "a" * 3500
            + " ```python\nprint('x')\n```"
            + " architecture optimize deploy microservice distributed"
            + " analyze compare why explain step by step"
        )
        msgs = []
        # 制造 10+ 轮对话 + 大上下文
        for i in range(10):
            msgs.append({"role": "user", "content": "a" * 500})
            msgs.append({"role": "assistant", "content": "b" * 500})
        # 最后一条复杂消息
        msgs.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": long_code_text},
                    {"type": "image_url", "image_url": {"url": "http://x"}},
                ],
            }
        )
        score = compute_complexity_score(msgs)
        assert score == 15  # theoretical max

    def test_empty_messages(self):
        assert compute_complexity_score([]) == 0

    def test_multimodal_text_extraction(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this image please"},
                    {"type": "image_url", "image_url": {"url": "http://x"}},
                ],
            }
        ]
        # 应该能提取 text 部分并评分
        score = compute_complexity_score(msgs)
        assert score >= 1  # at least +1 for image
