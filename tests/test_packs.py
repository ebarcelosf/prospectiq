"""Industry pack YAML schema sanity: each pack must load and meet enunciado minimums."""
from pathlib import Path

import pytest

from prospectiq.packs import load_pack

PACKS_DIR = Path(__file__).resolve().parents[1] / "industry_packs"


@pytest.mark.parametrize("key", ["saas", "healthcare", "finserv", "manufacturing"])
def test_industry_pack_loads_and_has_min_trackers(key):
    pack = load_pack(key, PACKS_DIR)
    assert len(pack.trackers.all_trackers()) >= 5, "enunciado requires ≥5 distinct trackers per industry"
    assert pack.loss_reasons, "loss_reasons must be non-empty for Closed-Lost deals"
    assert pack.role_pools.buyer or pack.role_pools.technical, "must have role personas"
    for stage_dict in (pack.deal_cycle_days, pack.acv_usd, pack.base_acv):
        assert stage_dict, "stage-keyed dicts must be populated"
