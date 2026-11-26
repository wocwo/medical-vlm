"""Ports：领域层依赖的最小接口。

这里只有协议，不依赖任何模型厂商、HTTP SDK 或数据库驱动。
"""

from medvlm.ports.models import TextModel, VisionModel

__all__ = ["TextModel", "VisionModel"]
