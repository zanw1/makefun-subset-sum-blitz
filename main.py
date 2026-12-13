import os
from math import gcd
from operator import add
from itertools import repeat


def sums(vals):
    if len(vals) >= 12:
        h = len(vals) // 2
        a = sums(vals[:h])
        b = sums(vals[h:])
        return [x + y for x in a for y in b]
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
    # with equal absolute value (one anchor sign fixed per half).
    d = span - 2 * t
    vals = sorted(a + [d], reverse=True) if d else sorted(a, reverse=True)
    m1 = len(vals) // 2
    p, q = vals[0], vals[1]
    left = set(map(abs, anchored(p, vals[2:m1 + 1])))
    g2 = vals[m1 + 1:]
    base = [v - sum(g2[7:]) for v in anchored(q, g2[:7])]
    for y in sums(g2[7:]):
        if not left.isdisjoint(map(abs, map(add, base, repeat(y + y)))):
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
    if t <= 350 << (n // 2) or (n > 30 and t <= 1 << 25):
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
