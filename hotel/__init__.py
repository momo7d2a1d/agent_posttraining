"""酒店预订场景：跨场景迁移实验的第二个场景。

模型只在电商售后场景上训练，直接在这个场景上评测（零样本迁移）。
工具名、参数字段、业务规则都和电商不同，测的是模型学到的是通用的 Agent 行为，
还是只认电商那套 schema。

这里的 ``state``、``tools``、``sandbox``、``prompt``、``spec`` 对应电商侧的
``sandbox/state.py``、``sandbox/tools.py``、``sandbox/env.py``、``tasks/policy.py``、
``tasks/spec.py``，接口刻意保持一致，所以执行循环和调用指标都能直接复用。
``generators`` 和 ``oracle`` 对应 ``tasks/generators/`` 和 ``tasks/oracle.py``。
"""

from .generators import generate_hotel_tasks
from .oracle import build_hotel_oracle_trajectory
from .prompt import build_hotel_prompt
from .sandbox import HotelSandbox
from .spec import HotelCallSpec, HotelTaskSpec
from .state import Booking, BookingStatus, HotelDatabase, HotelPolicy, Refund, RoomType
from .tools import HOTEL_TOOLS, HotelToolSpec

__all__ = [
    "HOTEL_TOOLS",
    "Booking",
    "BookingStatus",
    "HotelCallSpec",
    "HotelDatabase",
    "HotelPolicy",
    "HotelSandbox",
    "HotelTaskSpec",
    "HotelToolSpec",
    "Refund",
    "RoomType",
    "build_hotel_oracle_trajectory",
    "build_hotel_prompt",
    "generate_hotel_tasks",
]
