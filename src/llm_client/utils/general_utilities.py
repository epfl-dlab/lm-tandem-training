from typing import Optional
import enum
import logging
import random
import numpy as np
import torch


class ColorType(enum.Enum):
    DEFAULT = ""         # No ANSI code, uses terminal default
    BLACK = "\033[30m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    GRAY = "\033[90m"
    WHITE = "\033[97m"
    RESET = "\033[0m"


def print_c(message: str, color: ColorType = ColorType.DEFAULT) -> None:
    """
    Print a message with optional color formatting.

    Args:
        message (str): The message to print.
        color (ColorType): The color to format the message with.
                           Defaults to ColorType.DEFAULT (no color).
    """
    if color == ColorType.DEFAULT:
        print(message)
    else:
        print(f"{color.value}{message}{ColorType.RESET.value}")


def log_c(
        message: str,
        logger_instance: logging.Logger,
        color: ColorType = ColorType.DEFAULT,
        level: int = logging.INFO  # Changed log_type to level, type hint to int
) -> None:
    """
    Log a message with optional color formatting and specified logging level.

    Args:
        message (str): The message to log.
        logger_instance (logging.Logger): The logger instance to use.
        color (ColorType): The color to format the message with.
        level (int): The logging level to use (e.g., logging.INFO,
                     logging.WARNING, logging.ERROR). Defaults to logging.INFO.
    """
    if color != ColorType.DEFAULT:
        formatted_message = f"{color.value}{message}{ColorType.RESET.value}"
    else:
        # If no color is specified, use the message as is
        formatted_message = message

    # Use a dictionary to map levels to logger methods for cleaner code
    # or directly use logger_instance.log(level, formatted_message)
    logger_instance.log(level, formatted_message)


def set_random_seed(seed: Optional[int] = None) -> None:
    """
    Set the random seed for reproducibility.

    Args:
        seed (int): The seed value to set. Defaults to 42.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    else:
        random.seed()
        np.random.seed()
        torch.manual_seed(random.randint(0, 2**32 - 1))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(random.randint(0, 2**32 - 1))

    if seed is not None:
        print_c(f"Random seed set to {seed}", ColorType.GREEN)
