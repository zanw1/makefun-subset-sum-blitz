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
    counts = {}
    for x in vals:
        counts[x] = counts.get(x, 0) + 1
    if len(counts) == len(vals):
        return vals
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


def folded(a, t, span):
    # Equal-partition form: append d = span - 2t, then a signed assignment
    # summing to zero exists iff the two halves have anchored signed sums
    # with equal absolute value (one anchor sign fixed per half). The
    # stored half takes the smallest weights so its span is small; probe
    # blocks whose values all lie outside that span are clipped away
    # with bisects on the sorted probe base. When t is far from span/2
    # the clipping is strong enough that a smaller stored half wins.
    d = span - 2 * t
    vals = sorted(a + [d], reverse=True) if d else sorted(a, reverse=True)
    m = len(vals)
    left_n = m // 2 - 1
    if t * 4 <= span:
        left_n -= 1
        if t * 8 <= span:
            left_n -= 1
    if left_n < 1:
        left_n = 1
    left_items = vals[m - left_n:]
    right_items = vals[:m - left_n]
    p = left_items[0]
    q = right_items[0]
    span_left = sum(left_items)
    min_left = 2 * p - span_left
    left = set(map(abs, anchored(p, left_items[1:])))
    free = right_items[1:]
    k = 8 if len(free) > 8 else len(free)
    base = sorted(anchored(q, free[len(free) - k:]))
    down = [0] + [x - y for x, y in pairwise(base)]
    up = [0] + [y - x for x, y in pairwise(base)]
    tail = free[:len(free) - k]
    tail_sum = sum(tail)
    isdisjoint = left.isdisjoint
    if min_left <= 0:
        for y in sums(tail):
            delta = y + y - tail_sum
            i = bisect_left(base, -span_left - delta)
            j = bisect_right(base, span_left - delta)
            if i >= j:
                continue
            z = bisect_left(base, -delta, i, j)
            if i < z:
                seq = down[i:z]
                seq[0] = -delta - base[i]
                if not isdisjoint(accumulate(seq)):
                    return True
            if z < j:
                seq = up[z:j]
                seq[0] = base[z] + delta
                if not isdisjoint(accumulate(seq)):
                    return True
        return False
    for y in sums(tail):
        delta = y + y - tail_sum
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
    lo = sum([x for x in vals if x < 0])
    a = [abs(x) for x in vals if x]
    span = sum(a)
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
    if t <= 24 << (n // 2) or (n > 30 and t <= 1 << 25):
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
