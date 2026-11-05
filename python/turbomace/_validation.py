"""Small scalar conversion primitives; callers retain their own bounds and boolean policies."""


def as_float(name, value):
    """Convert a named scalar, normalizing conversion failures to the public argument error."""
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
