"""Business rules around the model, for inputs it cannot judge.

LightGBM is made of decision trees, so its score stops changing above the
largest amount it learned a split for: in the probe, 1,000 and 10,000 USD
scored exactly the same. Above the largest fraud amount in training, the
score says nothing about the amount.

The large-amount threshold is computed at training time from the training
split (see large_amount_threshold) and saved in metadata.json with the model.
"""

import math
from collections.abc import Iterable

AMOUNT_STEP = 500.0  # round the threshold up to the next multiple of this


def large_amount_threshold(fraud_amounts: Iterable[float], step: float = AMOUNT_STEP) -> float:
    """Just above the largest fraud amount, rounded up to the next step (1,376 -> 1,500).

    Always strictly above the largest amount: 1,500 -> 2,000, never 1,500.
    """
    amounts = [float(a) for a in fraud_amounts]
    if not amounts:
        raise ValueError("No fraud amounts: cannot compute the large-amount threshold.")
    return (math.floor(max(amounts) / step) + 1) * step


def apply_guardrails(amount: float, zone: str, large_amount: float) -> tuple[str, str | None]:
    """Raise the zone where the model cannot be trusted; never lower it.

    Returns the final zone and the name of the rule that changed it,
    or None if no rule fired.
    """
    if zone == "approve" and amount > large_amount:
        return "investigate", "large_amount"
    return zone, None
