"""Server checks for trusted training replies, independent of defense scores."""

from collections import Counter
import logging
import math

from fl_defense.data.client_identity import client_id
from fl_defense.detection.parameters import schema_json, validate_weights


def _validate_reply(message, server_round, nodes, node_counts, array_key, schema, expected_schema):
    node = message.metadata.src_node_id
    if node not in nodes or node_counts[node] != 1:
        raise ValueError("unrequested or duplicate source node")
    info = message.content["client-info"]
    if info["client-id"] != client_id(info["partition-id"]):
        raise ValueError("client ID and partition disagree")
    if type(info["server-round"]) is not int or info["server-round"] != server_round:
        raise ValueError("wrong training round")
    if info["weight-convention"] != "full-model" or info["weight-schema"] != expected_schema:
        raise ValueError("full-model convention or parameter schema mismatch")
    metrics = message.content["metrics"]
    for key, value in (("num-examples", metrics["num-examples"]), ("local-epochs", info["local-epochs"])):
        if type(value) is not int or value < 1:
            raise ValueError(f"invalid {key}")
    for key in ("train_loss", "train_acc"):
        value = metrics[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"invalid {key}")
    arrays = message.content[array_key]
    if list(arrays) != [str(i) for i in range(len(schema))]:
        raise ValueError("model array keys/order mismatch")
    validate_weights(arrays.to_numpy_ndarrays(), schema)


def verify_trusted_participation(server_round, replies, trusted_ids, nodes, array_key, schema):
    """Use partition identities for membership and node IDs only for transport checks."""
    strict = len(trusted_ids) > 1
    by_id = {cid: [] for cid in trusted_ids}
    node_counts = Counter(message.metadata.src_node_id for message in replies)
    for message in replies:
        if message.has_error():
            continue
        info = message.content.get("client-info", {})
        partition = info.get("partition-id")
        cid = client_id(partition) if type(partition) is int and partition >= 0 else None
        claimed = info.get("client-id")
        if cid in by_id:
            by_id[cid].append(message)
        if isinstance(claimed, str) and claimed != cid and claimed in by_id:
            by_id[claimed].append(message)

    expected_schema = schema_json(schema) if strict else None
    lines = [f"Round {server_round} - Trusted client participation"]
    received = missing = 0
    for cid, messages in by_id.items():
        if not messages:
            status = "Missing"
            missing += 1
        elif len(messages) > 1:
            status = "Duplicate"
        else:
            try:
                if strict:
                    _validate_reply(messages[0], server_round, nodes, node_counts, array_key, schema, expected_schema)
                status = "Received"
                received += 1
            except Exception as error:
                status = f"Invalid ({error})"
        lines.append(f"{cid} : {status}")
    lines.extend([f"Expected trusted clients : {len(trusted_ids)}",
                  f"Received trusted clients : {received}",
                  f"Missing trusted clients  : {missing}"])
    summary = "\n".join(lines)
    logging.getLogger("flwr").info("\n%s", summary)
    if strict and received != len(trusted_ids):
        raise ValueError(summary + "\nRequired trusted training responses failed verification before aggregation")
