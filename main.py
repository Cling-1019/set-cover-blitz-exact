import os
import sys

sys.setrecursionlimit(10000)


def minimum_cover(universe_size, masks):
    """Exact minimum set cover by branch and bound over bitmasks."""
    if universe_size == 0:
        return 0
    full = (1 << universe_size) - 1

    # Only maximal sets can appear in a minimum cover: a set contained
    # in another is always replaceable by the larger one.
    candidates = sorted({mask for mask in masks if mask}, key=int.bit_count, reverse=True)
    sets = [mask for mask in candidates
            if not any(mask != other and mask | other == other for other in candidates)]
    covered = 0
    for mask in sets:
        covered |= mask
    if covered != full:
        return -1

    covering = [[] for _ in range(universe_size)]
    for mask in sets:
        rest = mask
        while rest:
            low = rest & -rest
            covering[low.bit_length() - 1].append(mask)
            rest ^= low
    # Widest sets first, so descent tries the most covering option
    # before smaller ones without sorting at every node.
    covering = [tuple(sorted(options, key=int.bit_count, reverse=True))
                for options in covering]

    # Elements no two of which share a set each force a distinct set in
    # any cover, so the size of such a packing bounds the answer below.
    neighbourhood = []
    for options in covering:
        merged = 0
        for mask in options:
            merged |= mask
        neighbourhood.append(merged)
    widest = max(mask.bit_count() for mask in sets)

    # A greedy cover gives the first incumbent to prune against.
    remaining = full
    best = 0
    while remaining:
        mask = max(sets, key=lambda candidate: (candidate & remaining).bit_count())
        remaining &= ~mask
        best += 1

    seen_at = {}

    def descend(remaining, chosen):
        nonlocal best
        if not remaining:
            if chosen < best:
                best = chosen
            return
        if seen_at.get(remaining, universe_size + 1) <= chosen:
            return
        # Prune when even a lower bound on the sets still needed cannot
        # beat the incumbent: the widest set covers at most `widest`
        # new elements, and a packing of elements no two of which share
        # a set needs one set per element. Both stop early.
        if chosen + -(-remaining.bit_count() // widest) >= best:
            return
        packing = 0
        rest = remaining
        while rest:
            packing += 1
            if chosen + packing >= best:
                return
            low = rest & -rest
            rest &= ~neighbourhood[low.bit_length() - 1]
        seen_at[remaining] = chosen
        # The uncovered element with the fewest covering sets branches
        # least; a single option is forced.
        options = None
        option_count = len(sets) + 1
        scan = remaining
        while scan:
            low = scan & -scan
            current = covering[low.bit_length() - 1]
            if len(current) < option_count:
                options = current
                option_count = len(current)
                if option_count == 1:
                    break
            scan ^= low
        for mask in options:
            descend(remaining & ~mask, chosen + 1)

    descend(full, 0)
    return best


def main():
    input_directory = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_directory = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    input_name = os.listdir(input_directory)[0]
    with open(os.path.join(input_directory, input_name), "rb") as handle:
        numbers = list(map(int, handle.read().split()))

    answers = []
    position = 1 if numbers else 0
    for _ in range(numbers[0] if numbers else 0):
        universe_size, set_count = numbers[position], numbers[position + 1]
        position += 2
        masks = []
        for _ in range(set_count):
            size = numbers[position]
            position += 1
            mask = 0
            for element in numbers[position:position + size]:
                mask |= 1 << element
            position += size
            masks.append(mask)
        answers.append(str(minimum_cover(universe_size, masks)))

    os.makedirs(output_directory, exist_ok=True)
    output_name = input_name[:-3] + ".out" if input_name.endswith(".in") else input_name + ".out"
    with open(os.path.join(output_directory, output_name), "w", encoding="utf-8") as handle:
        handle.write("\n".join(answers) + ("\n" if answers else ""))


if __name__ == "__main__":
    main()
