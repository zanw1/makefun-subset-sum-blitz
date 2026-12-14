import os, gc
from math import gcd, sumprod
from operator import sub
from itertools import accumulate
from bisect import bisect_left, bisect_right
gc.disable()

def pieces(vals):
    if len(set(vals)) == len(vals):
        return vals
    counts = {}
    for x in vals:
        counts[x] = counts.get(x, 0) + 1
    out = []
    for x, c in counts.items():
        k = 1
        while c > k:
            out.append(k * x)
            c -= k
            k += k
        out.append(c * x)
    return out

def folded(a, t, span):
    # Folded MITM, centered probe kernel. m>=27 may use an all-even
    # left half (g2) via a clip-mass gate: left keys halve and a
    # single parity table of core subset sums can match (odd core
    # sum via pivot canonical form, even core sum because the tail
    # is then all even and the query parity is constant).
    d = span - 2 * t
    vals = a + [d] if d else a[:]
    vals.sort(reverse=True)
    m = len(vals)
    ln = max(1, m // 2 - 1 - (t * 3 <= span) - (t * 6 <= span))
    li, ri = vals[m - ln:], vals[:m - ln]
    g2 = False
    if m >= 27:
        evens = [v for v in vals if not v & 1]
        cl = evens[len(evens) - ln:] if len(evens) >= ln else []
        if cl and 2 * cl[0] <= sum(cl):
            if cl == li:
                g2 = True
            else:
                cr = vals[:]
                for v in cl:
                    cr.remove(v)
                s0, s2 = sum(li), sum(cl)
                u0, u2 = s0 * s0, s2 * s2
                if u2 * (u0 + 1.57 * (sumprod(ri, ri) + ri[0] ** 2)) < \
                        4 * u0 * (u2 + 1.57 * (sumprod(cr, cr) + cr[0] ** 2)):
                    g2, li, ri = True, cl, cr
    q, sl = ri[0], sum(li)
    # Blocked left set: smallest r weights form a signed-sum
    # template; each anchored high-block sum p either certifies
    # p >= sum(low) (all block values nonnegative, skip abs) or
    # falls back to map(abs, ...).
    div = 2 if g2 else 1
    factor = 3 - div
    r = min(6, ln - 1)
    low, high = li[ln - r:], li[:ln - r]
    zsteps = [sum(low) // div]
    prev = 0
    for w in low:
        n = len(zsteps)
        zsteps += zsteps
        zsteps[n] = factor * (prev - w)
        prev += w
    steps = [sum(high) // div]
    prev = 0
    for w in high[1:]:
        n = len(steps)
        steps += steps
        steps[n] = factor * (prev - w)
        prev += w
    left = set()
    blow = sum(low) // div
    for p in map(abs, accumulate(steps)):
        zsteps[0] = p + blow
        if p >= blow:
            left.update(accumulate(zsteps))
        else:
            left.update(map(abs, accumulate(zsteps)))
    free = ri[1:]
    k = min(9 if m >= 31 else 7 if m <= 26 else 8, len(free))
    core, tail = free[len(free) - k:], free[:len(free) - k]
    if g2 and not sum(core) & 1:
        odd = [w for w in tail if w & 1]
        if odd:
            tail.remove(odd[-1])
            core.append(odd[-1])
    cs, ts = sum(core), sum(tail)
    # Direct centered tail coordinates y = q - ts + 2z for tail
    # subset sums z; a probe can only match when |y| <= sl + cs.
    # Generation clips y above the reach (steps are nonnegative);
    # the lower clip is applied once at the end.
    reach = sl + cs
    base = q - ts
    if base > reach:
        return False
    ys, pref = [base], 0
    for w in tail:
        pref += w
        step = 2 * w
        if base + 2 * pref <= reach:
            ys += [y + step for y in ys]
        else:
            cap = reach - step
            ys += [y + step for y in ys if y <= cap]
    if base < -reach:
        ys = [y for y in ys if y >= -reach]
    if m >= 28 and t * 3 > span:
        ys.sort(key=abs)
    else:
        ys.sort()
    if len(set(tail)) < len(tail):
        ys = list(dict.fromkeys(ys))
    pivot = 0
    if g2 and cs & 1:
        pivot = next(w for w in core if w & 1)
        weights = list(core)
        weights.remove(pivot)
    else:
        weights = core if g2 else [2 * w for w in core]
    sums = [0]
    for w in weights:
        sums += [s + w for s in sums]
    radius = sl // div
    if pivot:
        tb = sorted(s + pivot if s & 1 else s for s in sums)
    else:
        sums.sort()
        if g2:
            p = ((cs - q + ts) // 2 + radius) & 1
            tb = [s for s in sums if s & 1 == p]
        else:
            tb = sums
    df = list(map(sub, tb, [0] + tb)) + [0]
    disj = left.isdisjoint
    for y in ys:
        x = (cs - y) // 2 if g2 else cs - y
        if pivot and (x + radius) & 1:
            x = cs - x
        i = bisect_left(tb, x - radius)
        mid = bisect_left(tb, x, i)
        j = bisect_right(tb, x + radius, mid)
        if mid < j:
            run = df[mid:j]
            run[0] = tb[mid] - x
            if not disj(accumulate(run)):
                return True
        if i < mid:
            run = df[mid:i:-1]
            run[0] = x - tb[mid - 1]
            if not disj(accumulate(run)):
                return True
    return False

def solve(vals, t):
    if t == 0 or t in vals:
        return True
    total = sum(vals)
    if t == total or total - t in vals:
        return True
    a = list(filter(None, map(abs, vals)))
    span = sum(a)
    t = (span - abs(2 * t - total)) // 2
    if t <= 0:
        return t == 0
    while a and max(a) > t:
        if t in a:
            return True
        a = [w for w in a if w < t]
        span = sum(a)
        if t > span:
            return False
        t = min(t, span - t)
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
    thr = 128 if n <= 20 else 64 if n <= 26 else 48
    if t <= thr << (n // 2) or (n > 30 and t <= 1 << 25):
        a.sort()
        reach = i = 0
        while i < n and a[i] <= reach + 1:
            reach += a[i]
            if reach >= t:
                return True
            i += 1
        bits = (1 << (reach + 1)) - 1
        mask = (1 << (t + 1)) - 1
        for w in a[i:]:
            bits |= (bits << w) & mask
            if bits.bit_length() > t:
                return True
        return False
    return folded(a, t, span)

def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(indir)[0]
    nums = list(map(int, open(indir + "/" + name, "rb").read().split()))
    out, i = [], 1
    for _ in range(nums[0]):
        n = nums[i]
        out.append("YES" if solve(nums[i + 2:i + 2 + n], nums[i + 1]) else "NO")
        i += 2 + n
    with open(outdir + "/" + name[:-3] + ".out", "w") as f:
        f.write("\n".join(out) + "\n")

if __name__ == "__main__":
    main()
    os._exit(0)
