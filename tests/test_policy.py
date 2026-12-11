"""系统提示词测试：验证提示词和政策常量保持一致。

提示词里的退货期天数和不可退品类是从 Policy 插值进去的。
如果哪天有人把其中一处改成写死的字符串，政策改了、提示词却没改，
模型就会按错的规则做决策——这个测试就是盯着这个的。
"""

from sandbox import Policy
from tasks import build_system_prompt


def test_prompt_mentions_default_return_window():
    """默认政策是 7 天退货期。"""
    assert "签收后 7 天内" in build_system_prompt(Policy())


def test_prompt_mentions_default_non_returnable_categories():
    """默认政策下生鲜和定制不可退，提示词里必须写出来。"""
    prompt = build_system_prompt(Policy())
    assert "生鲜" in prompt
    assert "定制" in prompt


def test_prompt_follows_custom_policy():
    """自定义政策时，提示词里的天数和品类必须跟着变。"""
    prompt = build_system_prompt(Policy(return_window_days=30, non_returnable_categories=["虚拟商品"]))
    assert "签收后 30 天内" in prompt
    assert "虚拟商品" in prompt
    assert "生鲜" not in prompt


def test_prompt_covers_every_policy_rule():
    """提示词必须讲清每一条会影响评分的政策，否则模型无从遵守。

    尤其第 5 条「不要猜测订单号」——M3 的对照实验发现，去掉这类约束后
    模型会在缺订单号时乱猜一个去调工具。
    """
    prompt = build_system_prompt(Policy())
    for keyword in (
        "未发货",
        "不能取消",
        "check_return",
        "实付金额",
        "不要猜测订单号",
        "如实告知用户",
        "不要调用任何工具",
    ):
        assert keyword in prompt, f"提示词里缺少「{keyword}」相关的规则"
