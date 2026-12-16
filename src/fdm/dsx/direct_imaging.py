"""One-shot preview metering for the SIA path, independent of scan exposure."""

from __future__ import annotations


def brightness(receipt):
    """Only use statistics and shutter metadata from the same CM74 callback."""
    if not isinstance(receipt, dict) or receipt.get("source") != "CM74-SIA":
        return None
    us = receipt.get("sia_exposure_us")
    p99 = receipt.get("gray_p99")
    mean = receipt.get("gray_mean")
    dark = receipt.get("dark_fraction")
    clipped = receipt.get("clipped_fraction")
    if not (
        receipt.get("callback_verified") is True and receipt.get("callback_error") == 0
        and receipt.get("sia_denominator") == 1_000_000
        and type(us) is int and 39 <= us <= 60_000_000
        and type(p99) is int and 0 <= p99 <= 255
        and isinstance(mean, (int, float)) and 0 <= mean <= 255
        and all(isinstance(f, (int, float)) and 0 <= f <= 1 for f in (dark, clipped))
    ):
        return None
    return {
        "us": us, "mean": round(mean, 2), "p99": p99,
        "dark": round(dark, 4), "clipped": round(clipped, 4),
    }


def next_shutter_us(stats):
    """Use highlight headroom for dark fields. Limit automatic trials to 0.1–80 ms."""
    us, mean, p99 = stats["us"], stats["mean"], stats["p99"]
    if stats["clipped"] > 0.08 or mean > 205:
        gain = 0.2 if stats["clipped"] > 0.8 else 0.6
    elif p99 < 135 and mean < 100:
        # At the driver's minimum shutter the image can be indistinguishable
        # from dark noise. Start at 2 ms, then use measured light on each shot.
        if us < 100 and p99 < 12:
            return 2000
        gain = min(5.0, 192 / max(p99, 1))
    else:
        return None
    proposed = max(100, min(80_000, round(us * gain)))
    if (proposed - us) * (gain - 1) <= 0:
        return None
    return proposed
