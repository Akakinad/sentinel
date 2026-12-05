"""Business rules around the model, for inputs it cannot judge.

LightGBM is made of decision trees, so its score stops changing above the
largest amount it learned a split for: in the probe, 1,000 and 10,000 USD
scored exactly the same. In the training data no fraud exceeds 1,376 USD,
so above that range the score says nothing about the amount.
"""

LARGE_AMOUNT = 1500.0  # just above the largest fraud amount in training (1,376 USD)


def apply_guardrails(amount: float, zone: str) -> tuple[str, str | None]:
    """Raise the zone where the model cannot be trusted; never lower it.

    Returns the final zone and the name of the rule that changed it,
    or None if no rule fired.
    """
    if zone == "approve" and amount > LARGE_AMOUNT:
        return "investigate", "large_amount"
    return zone, None
