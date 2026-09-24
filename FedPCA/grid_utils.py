"""Shared Grid helper: broadcast to every connected site, no sampling.

Used both by the plain protocol phases in `server_app.py` and by the
SecAgg(+) sub-protocol in `secagg.py` -- every phase of this app messages
EVERY connected site and blocks until EVERY site has replied; if any site is
missing or errors, the run aborts rather than aggregating a partial result.
"""

from collections.abc import Callable

from flwr.app import Message, RecordDict
from flwr.serverapp import Grid


def broadcast_all(
    grid: Grid,
    node_ids: list[int],
    content: RecordDict | Callable[[int], RecordDict],
    action: str,
    group_id: str,
) -> list[Message]:
    """Send content to every site (no sampling) and wait for every reply.

    `content` is either a single `RecordDict` sent to everyone, or a callable
    `node_id -> RecordDict` when each site needs its own, different payload
    (e.g. SecAgg+'s per-site neighbour lists).
    """
    make_content = content if callable(content) else (lambda _nid: content)
    messages = [
        grid.create_message(
            content=make_content(node_id),
            message_type=f"query.{action}",
            dst_node_id=node_id,
            group_id=group_id,
        )
        for node_id in node_ids
    ]
    replies = list(grid.send_and_receive(messages))

    got_ids = {r.metadata.src_node_id for r in replies}
    missing = set(node_ids) - got_ids
    if missing:
        raise RuntimeError(
            f"{len(missing)} site(s) did not reply during '{action}' "
            f"(node IDs: {missing}). Federated SVD requires every site to "
            "contribute every round -- aborting rather than aggregating a "
            "partial result."
        )
    for r in replies:
        if r.has_error():
            raise RuntimeError(f"Site {r.metadata.src_node_id} failed during '{action}': {r.error}")
    return replies
