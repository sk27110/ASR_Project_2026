def _error_rate(reference, prediction):
    """Levenshtein distance per reference unit. Empty references count insertions."""
    previous = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, actual in enumerate(prediction, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (expected != actual)))
        previous = current
    return previous[-1] / max(1, len(reference))


def calc_cer(target_text, predicted_text) -> float:
    return _error_rate(target_text, predicted_text)


def calc_wer(target_text, predicted_text) -> float:
    return _error_rate(target_text.split(), predicted_text.split())
