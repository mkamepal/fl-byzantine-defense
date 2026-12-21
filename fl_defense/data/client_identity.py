"""Stable logical identities independent of Flower worker scheduling."""


def client_id(partition_id):
    if not isinstance(partition_id, int) or isinstance(partition_id, bool) or partition_id < 0:
        raise ValueError("partition_id must be a non-negative integer")
    return f"client_{partition_id}"


def _validate_head_count(count):
    if type(count) is not int or count < 1:
        raise ValueError(f"trusted-head-count must be a positive integer, received {count!r}")


def get_trusted_client_ids(num_clients, trusted_head_count=1):
    """The first K logical partitions are fixed for the entire experiment."""
    _validate_head_count(trusted_head_count)
    if type(num_clients) is not int or num_clients < 1:
        raise ValueError("num-clients must be a positive integer")
    if trusted_head_count >= num_clients:
        raise ValueError(f"trusted-head-count ({trusted_head_count}) must be smaller than num-clients "
                         f"({num_clients}) so at least one regular client remains")
    return tuple(client_id(i) for i in range(trusted_head_count))


def trusted_ids_from_config(config):
    # Historical one-client baseline configurations predate the head count.
    if config["num-clients"] == 1 and "trusted-head-count" not in config:
        return (client_id(0),)
    return get_trusted_client_ids(config["num-clients"], config.get("trusted-head-count", 1))


def is_trusted_client(client_id, trusted_client_ids):
    return client_id in trusted_client_ids


def client_role(partition_id, trusted_head_count=1):
    _validate_head_count(trusted_head_count)
    client_id(partition_id)
    return "trusted_head" if partition_id < trusted_head_count else "client"


def trusted_client_summary(num_clients, trusted_ids):
    regular = [client_id(i) for i in range(len(trusted_ids), num_clients)]
    divider = "=" * 50
    return "\n".join([
        divider, "TRUSTED CLIENT CONFIGURATION", divider,
        f"Total clients             : {num_clients}",
        f"Trusted head count        : {len(trusted_ids)}",
        f"Regular client count      : {len(regular)}",
        f"Trusted client percentage : {len(trusted_ids) / num_clients:.2%}",
        f"Attack eligible clients   : {len(regular)}",
        "", "Trusted head clients:", *trusted_ids, "", "Regular clients:", *regular, divider,
    ])
