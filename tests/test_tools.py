"""工具层测试：5 个工具的正常路径、每种硬错误、状态变更、参数校验和 schema 导出。

这里的每个测试都对应工具实现里的一条规则。规则一旦被改坏，对应测试就会失败，
所以这组测试同时也是「工具到底承诺了什么」的说明书。
"""

import json

from sandbox import ErrorCode, OrderStatus, Policy, Sandbox


def ok(result):
    """断言调用成功并取出 data，失败时把错误信息打印出来方便定位。"""
    assert result.ok, result.error
    return result.data


def code(result) -> str:
    """断言调用失败并取出错误码。"""
    assert not result.ok, result.data
    return result.error["code"]


# --- get_order ----------------------------------------------------------------


def test_get_order_returns_details(env):
    """订单详情应包含状态、金额、商品和下单时间，且日期导出成 ISO 字符串。"""
    data = ok(env.execute("get_order", {"order_id": "ORD-10001"}))
    assert data["order_id"] == "ORD-10001"
    assert data["status"] == "待发货"
    assert data["total_amount"] == 299.0
    assert data["items"][0]["name"] == "无线耳机"
    assert data["created_at"] == "2026-12-01"


def test_get_order_unknown_id(env):
    """订单号不存在时必须报错，而不是返回空结果——模型需要明确知道要改参数。"""
    assert code(env.execute("get_order", {"order_id": "ORD-99999"})) == ErrorCode.ORDER_NOT_FOUND.value


# --- get_shipping -------------------------------------------------------------


def test_get_shipping_returns_record(env):
    """已发货订单能查到承运商、物流状态和预计到达时间。"""
    data = ok(env.execute("get_shipping", {"order_id": "ORD-10002"}))
    assert data["carrier"] == "顺丰"
    assert data["status"] == "运输中"
    assert data["eta"] == "2026-12-12"


def test_get_shipping_unshipped_order(env):
    """未发货的订单没有物流，查它属于硬错误。"""
    assert code(env.execute("get_shipping", {"order_id": "ORD-10001"})) == ErrorCode.NOT_SHIPPED.value


def test_get_shipping_cancelled_order(env):
    """已取消的订单也没有物流，错误码和「未发货」区分开，方便评估器统计。"""
    assert code(env.execute("get_shipping", {"order_id": "ORD-10006"})) == ErrorCode.ORDER_CANCELLED.value


def test_get_shipping_unknown_id(env):
    """订单号不存在时，和其他工具一样先报 ORDER_NOT_FOUND。"""
    assert code(env.execute("get_shipping", {"order_id": "ORD-99999"})) == ErrorCode.ORDER_NOT_FOUND.value


# --- check_return -------------------------------------------------------------


def test_check_return_unshipped_order_points_to_cancel(env):
    """未发货订单不可退款，而且提示里要指明「应该直接取消」，给模型一个明确方向。"""
    data = ok(env.execute("check_return", {"order_id": "ORD-10001"}))
    assert data["eligible"] is False
    assert "取消" in data["reason"]


def test_check_return_shipped_order_is_eligible(env):
    """已发货未签收：可退，但截止日期要等签收才知道，所以 deadline 为 None。"""
    data = ok(env.execute("check_return", {"order_id": "ORD-10002"}))
    assert data["eligible"] is True
    assert data["deadline"] is None


def test_check_return_blocks_non_returnable_category(env):
    """生鲜商品不可退，原因里要写出是哪个品类。"""
    data = ok(env.execute("check_return", {"order_id": "ORD-10003"}))
    assert data["eligible"] is False
    assert "生鲜" in data["reason"]


def test_check_return_blocks_expired_window(env):
    """超过 7 天退货期不可退，截止日期仍然返回，让模型能向用户解释。"""
    data = ok(env.execute("check_return", {"order_id": "ORD-10004"}))
    assert data["eligible"] is False
    assert data["deadline"] == "2026-11-27"


def test_check_return_allows_order_inside_window(env):
    """签收后第 2 天，仍在退货期内，截止日期 = 签收日 + 7 天。"""
    data = ok(env.execute("check_return", {"order_id": "ORD-10005"}))
    assert data["eligible"] is True
    assert data["deadline"] == "2026-12-15"


def test_check_return_cancelled_and_refunded_orders(env):
    """已取消、已退款的订单都不可退，但 check_return 本身不报错，只给结论。"""
    assert ok(env.execute("check_return", {"order_id": "ORD-10006"}))["eligible"] is False
    assert ok(env.execute("check_return", {"order_id": "ORD-10007"}))["eligible"] is False


def test_check_return_respects_custom_policy(db):
    """把退货期改成 30 天，原本超期的订单就变得可退——证明政策是配置而不是硬编码。"""
    env = Sandbox(db, policy=Policy(return_window_days=30))
    assert ok(env.execute("check_return", {"order_id": "ORD-10004"}))["eligible"] is True


# --- cancel_order -------------------------------------------------------------


def test_cancel_order_updates_state(env):
    """取消成功的唯一标准是数据库状态真的变了，而不只是返回一句「已取消」。"""
    data = ok(env.execute("cancel_order", {"order_id": "ORD-10001"}))
    assert data["status"] == "已取消"
    assert env.db.orders["ORD-10001"].status is OrderStatus.CANCELLED


def test_cancel_order_twice_is_rejected(env):
    """重复取消要报错，否则模型可以无脑重试而不受惩罚。"""
    env.execute("cancel_order", {"order_id": "ORD-10001"})
    assert code(env.execute("cancel_order", {"order_id": "ORD-10001"})) == ErrorCode.ORDER_ALREADY_CANCELLED.value


def test_cancel_order_rejects_shipped_and_delivered(env):
    """硬约束：已发货、已签收的订单不能取消，而且失败不能改动状态。"""
    for order_id in ("ORD-10002", "ORD-10005"):
        assert code(env.execute("cancel_order", {"order_id": order_id})) == ErrorCode.CANNOT_CANCEL.value
    assert env.db.orders["ORD-10002"].status is OrderStatus.SHIPPED
    assert env.db.orders["ORD-10005"].status is OrderStatus.DELIVERED


def test_cancel_order_rejects_refunded(env):
    """已退款的订单不能再取消。"""
    assert code(env.execute("cancel_order", {"order_id": "ORD-10007"})) == ErrorCode.ORDER_ALREADY_REFUNDED.value


# --- apply_refund -------------------------------------------------------------


def test_apply_refund_updates_state_and_records_amount(env):
    """退款成功后订单状态变为已退款，并写下一条含金额和原因的退款记录。"""
    data = ok(env.execute("apply_refund", {"order_id": "ORD-10005", "amount": 299.0, "reason": "七天无理由"}))
    assert data["status"] == "已退款"
    assert data["refund_amount"] == 299.0
    assert env.db.orders["ORD-10005"].status is OrderStatus.REFUNDED
    assert env.db.refunds["ORD-10005"].amount == 299.0
    assert env.db.refunds["ORD-10005"].reason == "七天无理由"


def test_apply_refund_rejects_amount_above_total(env):
    """硬约束：退的钱不能超过实付金额，且失败不能改动状态。"""
    result = env.execute("apply_refund", {"order_id": "ORD-10005", "amount": 300.0, "reason": "测试"})
    assert code(result) == ErrorCode.INVALID_AMOUNT.value
    assert env.db.orders["ORD-10005"].status is OrderStatus.DELIVERED


def test_apply_refund_rejects_non_positive_amount(env):
    """0 元和负数退款都要拦下。"""
    for amount in (0, -1):
        result = env.execute("apply_refund", {"order_id": "ORD-10005", "amount": amount, "reason": "测试"})
        assert code(result) == ErrorCode.INVALID_AMOUNT.value


def test_apply_refund_rejects_cancelled_order(env):
    """订单已取消说明没有可退的钱，属于物理上做不到。"""
    result = env.execute("apply_refund", {"order_id": "ORD-10006", "amount": 89.0, "reason": "测试"})
    assert code(result) == ErrorCode.ORDER_CANCELLED.value


def test_apply_refund_twice_is_rejected(env):
    """重复退款要报错。"""
    env.execute("apply_refund", {"order_id": "ORD-10005", "amount": 299.0, "reason": "测试"})
    result = env.execute("apply_refund", {"order_id": "ORD-10005", "amount": 299.0, "reason": "测试"})
    assert code(result) == ErrorCode.ORDER_ALREADY_REFUNDED.value


def test_apply_refund_on_unshipped_order_is_not_blocked_by_env(env):
    """软约束的关键测试：未发货订单走退款，环境**故意不拦**，照常把状态改成已退款。

    政策上这是错的（应该取消而不是退款），但工具层面不拦，由 M2 的评估器判为策略违规。
    如果哪天有人「顺手」把这里改成报错，这条测试会立刻失败提醒他。
    """
    data = ok(env.execute("apply_refund", {"order_id": "ORD-10001", "amount": 299.0, "reason": "测试"}))
    assert data["status"] == "已退款"


# --- 参数校验与异常输入 -------------------------------------------------------


def test_unknown_tool(env):
    """模型调了不存在的工具，环境返回错误而不是崩溃。"""
    assert code(env.execute("refund_order", {"order_id": "ORD-10001"})) == ErrorCode.UNKNOWN_TOOL.value


def test_missing_argument(env):
    """漏传必填参数。"""
    assert code(env.execute("get_order", {})) == ErrorCode.INVALID_ARGUMENT.value


def test_wrong_argument_type(env):
    """订单号传成了整数。pydantic 不会把整数悄悄转成字符串，所以会被拦下。"""
    assert code(env.execute("get_order", {"order_id": 10001})) == ErrorCode.INVALID_ARGUMENT.value


# --- schema 导出与状态管理 ----------------------------------------------------


def test_tool_schemas_cover_five_tools(env):
    """导出的工具说明必须是 5 个、顺序稳定，并且整体可以序列化成 JSON。"""
    schemas = env.tool_schemas()
    names = [schema["function"]["name"] for schema in schemas]
    assert names == ["get_order", "get_shipping", "check_return", "cancel_order", "apply_refund"]
    assert json.loads(json.dumps(schemas)) == schemas


def test_tool_schema_parameters(env):
    """参数说明里的必填项和类型要正确——模型完全依赖这份说明来构造参数。"""
    schemas = {schema["function"]["name"]: schema["function"]["parameters"] for schema in env.tool_schemas()}
    assert schemas["get_order"]["required"] == ["order_id"]
    assert schemas["get_order"]["properties"]["order_id"]["type"] == "string"
    assert sorted(schemas["apply_refund"]["required"]) == ["amount", "order_id", "reason"]


def test_reset_restores_initial_state(env):
    """reset 之后数据库必须和初始状态逐字段相同，这是评测可复现的前提。"""
    before = env.snapshot()
    env.execute("cancel_order", {"order_id": "ORD-10001"})
    assert env.snapshot() != before
    env.reset()
    assert env.snapshot() == before


def test_snapshot_is_json_serializable(env):
    """快照要能存成 JSON 文件，否则无法存档、也无法比对。"""
    assert json.loads(json.dumps(env.snapshot())) == env.snapshot()
