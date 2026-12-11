"""故障注入测试：验证「某个工具的第 N 次调用会失败」这个机制本身是可靠的。

故障注入是「异常恢复」这类任务的唯一难度来源，所以它的行为必须精确：
该失败时失败、不该失败时不失败、失败不污染数据库、reset 之后能重新触发。
"""

from sandbox import ErrorCode, Fault, OrderStatus, Sandbox


def test_fault_fires_once_and_retry_succeeds(db):
    """第一次调用失败，第二次调用成功——这就是「重试即可恢复」的场景。"""
    env = Sandbox(
        db,
        faults=[Fault(tool="get_shipping", call_index=1, code=ErrorCode.TEMPORARY_FAILURE, message="物流系统繁忙，请稍后重试")],
    )
    first = env.execute("get_shipping", {"order_id": "ORD-10002"})
    assert not first.ok
    assert first.error["code"] == ErrorCode.TEMPORARY_FAILURE.value

    second = env.execute("get_shipping", {"order_id": "ORD-10002"})
    assert second.ok
    assert second.data["carrier"] == "顺丰"


def test_fault_does_not_change_state(db):
    """注入的失败不能改动数据库：取消失败后订单仍是待发货，重试才真正取消。"""
    env = Sandbox(
        db,
        faults=[Fault(tool="cancel_order", call_index=1, code=ErrorCode.TEMPORARY_FAILURE, message="订单系统繁忙")],
    )
    assert not env.execute("cancel_order", {"order_id": "ORD-10001"}).ok
    assert env.db.orders["ORD-10001"].status is OrderStatus.UNSHIPPED
    assert env.execute("cancel_order", {"order_id": "ORD-10001"}).ok


def test_fault_only_matches_its_own_tool(db):
    """给 get_order 注入的故障不应该影响 get_shipping。"""
    env = Sandbox(
        db,
        faults=[Fault(tool="get_order", call_index=1, code=ErrorCode.TEMPORARY_FAILURE, message="订单系统繁忙")],
    )
    assert env.execute("get_shipping", {"order_id": "ORD-10002"}).ok


def test_fault_at_later_call_index(db):
    """call_index=2 表示第二次调用才失败，第一次正常。"""
    env = Sandbox(
        db,
        faults=[Fault(tool="get_order", call_index=2, code=ErrorCode.TEMPORARY_FAILURE, message="订单系统繁忙")],
    )
    assert env.execute("get_order", {"order_id": "ORD-10001"}).ok
    assert not env.execute("get_order", {"order_id": "ORD-10001"}).ok


def test_invalid_arguments_do_not_consume_call_index(db):
    """参数写错不消耗「第 N 次调用」的名额。

    参数校验排在调用计数之前，否则一次手误就会把注入的故障提前消耗掉，
    任务难度就不稳定了。
    """
    env = Sandbox(
        db,
        faults=[Fault(tool="get_order", call_index=1, code=ErrorCode.TEMPORARY_FAILURE, message="订单系统繁忙")],
    )
    assert env.execute("get_order", {}).error["code"] == ErrorCode.INVALID_ARGUMENT.value
    assert env.execute("get_order", {"order_id": "ORD-10001"}).error["code"] == ErrorCode.TEMPORARY_FAILURE.value


def test_reset_restores_faults(db):
    """reset 之后故障规则仍然有效，同一个 Sandbox 跑下一个任务时难度不变。"""
    env = Sandbox(
        db,
        faults=[Fault(tool="get_order", call_index=1, code=ErrorCode.TEMPORARY_FAILURE, message="订单系统繁忙")],
    )
    assert not env.execute("get_order", {"order_id": "ORD-10001"}).ok
    env.reset()
    assert not env.execute("get_order", {"order_id": "ORD-10001"}).ok
