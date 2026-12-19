"""Register selection shared by the render engine and desktop preview."""
from math import log2

import numpy as np


def note_metrics(source, converted, envelope, semitones, threshold=392):
    """Use source G4+ frames as a fixed denominator, including missing notes."""
    high = (source >= threshold) & (envelope > .05*np.percentile(envelope, 97))
    detected = high & (converted > 0)
    missed = high & ~detected
    changes = np.flatnonzero(np.diff(np.r_[False, missed, False].astype(int)))
    gaps = changes[1::2] - changes[::2]
    n = int(high.sum())
    cents = 1200*np.log2(converted[detected]/source[detected])-100*semitones
    return {"source_threshold_hz": threshold, "source_seconds": n/100,
            "detected_pct": round(100*int(detected.sum())/n, 2) if n else None,
            "within_50_cents_pct": round(100*int((np.abs(cents) <= 50).sum())/n, 2) if n else None,
            "longest_undetected_ms": int(gaps.max(initial=0))*10}


def register(hz):
    # A soft range prior, not a measured range for the character.
    low, center, high = (69 + 12 * log2(value / 440) for value in hz)

    def cost(step):
        return ((center+step-63)**2 + 2*max(0, 53-low-step)**2 +
                2*max(0, high+step-77)**2 + (12 if step else 0))

    return min([0, 12, -12], key=cost)


def backing_key(step):
    # Use the smallest equivalent key change to minimize artifacts.
    return step - 12 if step > 6 else step + 12 if step < -6 else step
