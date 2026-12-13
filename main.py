import os
import gc
from math import gcd
from operator import add, sub
from itertools import repeat, accumulate, pairwise
from bisect import bisect_left, bisect_right

gc.disable()


def sums(vals):
    s = [0]
    for x in vals:
        s += [y + x for y in s]
    return s


def pieces(vals):
    if len(set(vals)) == len(vals):
        return vals
    counts = {}
    for x in vals:
        counts[x] = counts.get(x, 0) + 1
    out = []
    for x, c in counts.items():
        k = 1
        while c:
            if k > c:
                k = c
            out.append(k * x)
            c -= k
            k += k
    return out


def anchored(p, rest):
    r = [p - sum(rest)]
    for x in rest:
        x += x
        r += [v + x for v in r]
    return r


def left_keys(items):
    # Folded keys |signed sums| with items[0] anchored positive, built
    # from the binary-counter carry differences: the step list doubles
    # by C-level list copying and only one entry per weight is new, so
    # accumulate+abs+set does all per-key work in C.
    total = sum(items)
    steps = [2 * items[0] - total]
    prev = 0
    for w in items[1:]:
        n = len(steps)
        steps += steps
        steps[n] = 2 * (w - prev)
        prev += w
    return set(map(abs, accumulate(steps)))


def folded(a, t, span):
    # Append d = span - 2t; a signed assignment summing to zero exists
    # iff the two halves have anchored signed sums of equal absolute
    # value. The stored half takes the smallest weights (smaller span,
    # stronger clipping); the probe base is the sorted anchored sums
    # of the smallest free weights, tail subsets give block offsets.
    # Only tail offsets that can reach the stored span are generated
    # (truncated doubling), sorted so live blocks come first. The
    # base is symmetric about the anchor q, so the negative arm of a
    # block reuses the same ascending difference tuple reflected.
    d = span - 2 * t
    vals = sorted(a + [d], reverse=True) if d else sorted(a, reverse=True)
    m = len(vals)
    left_n = m // 2 - 1
    if t * 3 <= span:
        left_n -= 1
        if t * 6 <= span:
            left_n -= 1
    if left_n < 1:
        left_n = 1
    left_items = vals[m - left_n:]
    right_items = vals[:m - left_n]
    p = left_items[0]
    q = right_items[0]
    span_left = sum(left_items)
    min_left = 2 * p - span_left
    left = left_keys(left_items)
    free = right_items[1:]
    k = 9 if m >= 31 else 7 if m <= 26 else 8
    if len(free) < k:
        k = len(free)
    base = sorted(anchored(q, free[len(free) - k:]))
    tail = free[:len(free) - k]
    tail_sum = sum(tail)
    isdisjoint = left.isdisjoint
    dlo = -span_left - base[-1]
    dhi = span_left - base[0]
    lo = -((-dlo - tail_sum) // 2)
    if lo < 0:
        lo = 0
    hi = (dhi + tail_sum) // 2
    if hi > tail_sum:
        hi = tail_sum
    if lo > hi:
        return False
    zs = [0]
    for w in tail:
        cap = hi - w
        if cap >= 0:
            zs += [z + w for z in zs if z <= cap]
    if m >= 28 and t * 3 > span:
        # Probe set of a block depends only on |q + delta| (base is
        # symmetric about q); ordering blocks by that center puts the
        # densest overlap first on central instances.
        reach = span_left + base[-1] - q
        deltas = [c - q for c in sorted(
            abs(q + 2 * z - tail_sum) for z in zs
            if z >= lo and abs(q + 2 * z - tail_sum) <= reach)]
    else:
        deltas = sorted(2 * z - tail_sum for z in zs if z >= lo)
    if len(set(vals)) < m:
        deltas = list(dict.fromkeys(deltas))
    if min_left <= 0:
        nbase = len(base)
        top = base[-1]
        diffs = tuple(y - x for x, y in pairwise(base))
        for delta in deltas:
            i = bisect_left(base, -delta)
            hi2 = span_left - delta
            j = nbase if hi2 >= top else bisect_right(base, hi2, i)
            if i < j and not isdisjoint(
                    accumulate(diffs[i:j - 1], initial=base[i] + delta)):
                return True
            if i:
                r = nbase - i
                hi2 = span_left + 2 * q + delta
                j = nbase if hi2 >= top else bisect_right(base, hi2, r)
                if r < j and not isdisjoint(
                        accumulate(diffs[r:j - 1],
                                   initial=base[r] - 2 * q - delta)):
                    return True
        return False
    for delta in deltas:
        i = bisect_left(base, -span_left - delta)
        j = bisect_right(base, -min_left - delta)
        if i < j and not isdisjoint(map(sub, repeat(-delta), base[i:j])):
            return True
        i = bisect_left(base, min_left - delta)
        j = bisect_right(base, span_left - delta)
        if i < j and not isdisjoint(map(add, base[i:j], repeat(delta))):
            return True
    return False


def solve(vals, t):
    if t == 0:
        return True
    a = [abs(x) for x in vals if x]
    span = sum(a)
    lo = (sum(vals) - span) // 2
    t -= lo
    if t < 0 or t > span:
        return False
    if t > span - t:
        t = span - t
    while a and max(a) > t:
        if t in a:
            return True
        a = [w for w in a if w < t]
        span = sum(a)
        if t > span:
            return False
        if t > span - t:
            t = span - t
    if t == 0 or t in a:
        return True
    g = gcd(*a)
    if g > 1:
        if t % g:
            return False
        a = [w // g for w in a]
        t //= g
        span //= g
    n = len(a)
    if n >= 18:
        a = pieces(a)
        n = len(a)
        span = sum(a)
        if t > span - t:
            t = span - t
    thr = 128 if n <= 20 else 64 if n <= 26 else 48
    if t <= thr << (n // 2) or (n > 30 and t <= 1 << 25):
        a.sort()
        reach = 0
        i = 0
        while i < n and a[i] <= reach + 1:
            reach += a[i]
            if reach >= t:
                return True
            i += 1
        bits = (1 << (reach + 1)) - 1
        mask = (1 << (t + 1)) - 1
        for w in a[i:]:
            bits |= (bits << w) & mask
            if bits.bit_length() == t + 1:
                return True
        return False
    return folded(a, t, span)


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(indir)[0]
    with open(indir + "/" + name, "rb") as f:
        nums = list(map(int, f.read().split()))
    out = []
    i = 1
    for _ in range(nums[0]):
        n = nums[i]
        t = nums[i + 1]
        vals = nums[i + 2:i + 2 + n]
        i += 2 + n
        out.append("YES" if solve(vals, t) else "NO")
    with open(outdir + "/" + name[:-3] + ".out", "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
