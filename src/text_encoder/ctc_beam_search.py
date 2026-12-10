from math import exp, log1p


def _logadd(left, right):
    high, low = max(left, right), min(left, right)
    return high if high == float("-inf") else high + log1p(exp(low - high))


def ctc_prefix_beam_search(log_probs, beam_width=10):
    """Return the highest-scoring token prefix. The CTC blank has index zero."""
    if beam_width < 1:
        raise ValueError("beam_width must be positive")

    impossible = float("-inf")
    beam = {(): (0.0, impossible)}
    for frame in log_probs.tolist():
        candidates = {}
        for prefix, (blank, nonblank) in beam.items():
            total = _logadd(blank, nonblank)
            previous_blank, previous_nonblank = candidates.get(
                prefix, (impossible, impossible)
            )
            candidates[prefix] = (
                _logadd(previous_blank, total + frame[0]), previous_nonblank
            )

            for token, score in enumerate(frame[1:], start=1):
                repeated = bool(prefix) and token == prefix[-1]
                if repeated:
                    ending_blank, ending_token = candidates[prefix]
                    candidates[prefix] = (
                        ending_blank, _logadd(ending_token, nonblank + score)
                    )

                extended = prefix + (token,)
                ending_blank, ending_token = candidates.get(
                    extended, (impossible, impossible)
                )
                candidates[extended] = (
                    ending_blank, _logadd(ending_token, (blank if repeated else total) + score)
                )

        ranked = sorted(candidates, key=lambda prefix: _logadd(*candidates[prefix]), reverse=True)
        beam = {prefix: candidates[prefix] for prefix in ranked[:beam_width]}

    return next(iter(beam))
