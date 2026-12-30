"""Find the one click that the others contradict."""

import math
import os
from concurrent.futures import ThreadPoolExecutor


def suspect_click(count, judge):
    """Index of the click to check, or None if no single click stands out.

    `judge` takes a list of click indices and returns the RMS error of the best fit to
    those clicks alone, and whether that answer is certain.

    A click is named only if it is the only one whose removal makes the answer certain,
    and no other removal lowers the error more. Either sign alone can point at a good
    click, and leaving that out can give a wrong chunk.
    """
    subsets = [[j for j in range(count) if j != i] for i in range(count)]
    # Few threads, because each solve needs memory and the matcher has its own threads.
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        verdicts = list(pool.map(judge, subsets))
    settled = [i for i, (_, certain) in enumerate(verdicts) if certain]
    if len(settled) != 1:
        return None
    lowest = min((rms for rms, _ in verdicts), default=math.inf)
    return settled[0] if verdicts[settled[0]][0] <= lowest else None
