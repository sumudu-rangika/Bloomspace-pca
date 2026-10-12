"""Shared Grid helper: broadcast to every connected site, no sampling.

Used both by the plain protocol phases in `server_app.py` and by the
SecAgg sub-protocol in `secagg.py` -- every phase of this app messages
EVERY connected site and blocks until EVERY site has replied; if any site is
missing or errors, the run aborts rather than aggregating a partial result.
"""

import numpy as np
from flwr.app import Message, RecordDict, ConfigRecord, ArrayRecord, MessageType
from flwr.common import Array
from flwr.serverapp import Grid

from .utils import encode_complex_config

class Broadcast:
    def __init__(self, grid: Grid, node_ids: list[int]):
        self.grid = grid
        self.node_ids = node_ids

    def send(
        self,
        action: str,
        config: dict | None = None,
        arrays: dict | None = None,
        group_id: str | None = None,
        message_type: str | None = None,
    ) -> list[Message]:

        if "::" in action:
            act, stage = action.split("::", 1)
        else:
            act, stage = action, None

        config = config or {}
        config["_stage"] = stage
        config = encode_complex_config(config) # unpacks complex types

        content_dict = {"config": ConfigRecord(config)}
        if arrays:
            content_dict["arrays"] = ArrayRecord({
                k: v if isinstance(v, Array) else Array(np.asarray(v))
                for k, v in arrays.items()
            })

        content = RecordDict(content_dict)

        group_id = group_id or action
        msg_type = message_type or f"query.{act}"

        messages = [
            Message(
                content=content,
                message_type=msg_type,
                dst_node_id=node_id,
                group_id=group_id,
            )
            for node_id in self.node_ids
        ]

        replies = list(self.grid.send_and_receive(messages))

        got_ids = {r.metadata.src_node_id for r in replies}
        missing = set(self.node_ids) - got_ids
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
            if not r.has_content():
                raise RuntimeError("Client returned no content.")

        if replies and "config" in replies[0].content and "_partition_id" in replies[0].content["config"]:
            replies = sorted(replies, key=lambda r: int(r.content["config"]["_partition_id"]))

        return replies
