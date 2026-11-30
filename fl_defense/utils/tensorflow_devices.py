"""Configure each Flower process before TensorFlow initializes its devices."""

import logging
import os

import tensorflow as tf


_logger = logging.getLogger("flwr")


def configure_server_devices():
    """Keep the CPU server from reserving VRAM during runtime initialization."""
    if not tf.config.get_visible_devices("GPU"):
        return
    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError as error:
        raise RuntimeError(
            "Server GPU visibility must be configured before TensorFlow initializes. "
            "Start a fresh Flower runtime process."
        ) from error
    _logger.info("[tensorflow-devices] pid=%s server GPUs hidden; CPU execution", os.getpid())


def configure_client_devices():
    """Enable growth inside the worker; launcher environment may not reach it."""
    for gpu in tf.config.get_visible_devices("GPU"):
        if tf.config.experimental.get_memory_growth(gpu) is True:
            continue
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as error:
            raise RuntimeError(
                "Client GPU memory growth must be configured before TensorFlow "
                "initializes. Start a fresh Flower worker process."
            ) from error
        _logger.info("[tensorflow-devices] pid=%s client GPU=%s memory_growth=true",
                     os.getpid(), gpu.name)
