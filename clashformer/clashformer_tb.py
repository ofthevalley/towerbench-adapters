"""TowerBench wrapper for ClashFormer v4: the author's ClashFormerV4Bot unchanged, with the harness's
Bot base class supplying the interface methods it does not define (game_stats)."""
from towerbench.bots import Bot
from crforge_v4_bot import ClashFormerV4Bot


class ClashFormerV4TB(ClashFormerV4Bot, Bot):
    pass


def make(**kwargs):
    return ClashFormerV4TB(**kwargs)
