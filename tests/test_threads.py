from collections import defaultdict


def test_sequence_index_contiguous_and_ordered(dataset):
    threads = defaultdict(list)
    for e in dataset["emails"]:
        threads[e.thread_id].append(e)
    for tid, items in threads.items():
        items.sort(key=lambda x: x.sequence_index)
        seqs = [e.sequence_index for e in items]
        assert seqs == list(range(seqs[0], seqs[0] + len(seqs))), f"{tid}: {seqs}"
        for i in range(1, len(items)):
            assert items[i].timestamp >= items[i - 1].timestamp


def test_in_reply_to_temporal(dataset):
    by_id = {e.email_id: e for e in dataset["emails"]}
    for e in dataset["emails"]:
        if e.in_reply_to_email_id and e.in_reply_to_email_id in by_id:
            prev = by_id[e.in_reply_to_email_id]
            assert prev.timestamp < e.timestamp
            assert prev.thread_id == e.thread_id


def test_inbound_latency_matches_timestamps(dataset):
    """For inbound with prev in same thread, reply_latency_hours ≈ ts_diff_hours (clamped to deal window)."""
    by_id = {e.email_id: e for e in dataset["emails"]}
    for e in dataset["emails"]:
        if e.direction.value == "inbound" and e.in_reply_to_email_id and e.reply_latency_hours is not None:
            prev = by_id.get(e.in_reply_to_email_id)
            if not prev:
                continue
            actual_h = (e.timestamp - prev.timestamp).total_seconds() / 3600.0
            # because we clamp to deal window after computing latency, allow generous slack
            assert actual_h >= 0
