def test_counts(dataset):
    assert len(dataset["companies"]) == 3
    assert len(dataset["deals"]) >= 3
    assert len(dataset["emails"]) > 0
    assert len(dataset["meetings"]) > 0


def test_fk_resolution(dataset):
    company_ids = {c.company_id for c in dataset["companies"]}
    contact_ids = {c.contact_id for c in dataset["contacts"]}
    rep_ids = {r.rep_id for r in dataset["reps"]}
    deal_ids = {d.deal_id for d in dataset["deals"]}

    for c in dataset["contacts"]:
        assert c.company_id in company_ids
    for d in dataset["deals"]:
        assert d.company_id in company_ids
        assert d.primary_contact_id in contact_ids
        assert d.rep_id in rep_ids
    for e in dataset["emails"]:
        assert e.deal_id in deal_ids
    for m in dataset["meetings"]:
        assert m.deal_id in deal_ids
        assert any(a in rep_ids for a in m.attendee_ids)
        assert any(a in contact_ids for a in m.attendee_ids)


def test_deal_cycle_in_range(dataset):
    for d in dataset["deals"]:
        cycle = (d.expected_close_at - d.opened_at).days
        assert 30 <= cycle <= 90, f"cycle {cycle} for {d.deal_id}"


def test_closed_lost_has_loss_reason(dataset):
    for d in dataset["deals"]:
        if d.stage.value == "Closed-Lost":
            assert d.loss_reason
        if d.stage.value == "Closed-Won":
            assert d.loss_reason is None
            assert d.closed_at is not None
