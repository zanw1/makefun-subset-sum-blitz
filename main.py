import os, gc
from math import gcd, sumprod
from operator import sub
from itertools import accumulate
from _bisect import bisect_left, bisect_right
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

def carry(weights, base, factor):
    steps, prev = [base], 0
    for w in weights:
        n = len(steps)
        steps += steps
        steps[n] = factor * (prev - w)
        prev += w
    return steps

def compact_q(q0):
    if 1 << 29 <= q0 < 1 << 30:
        return q0
    if q0 < 1 << 30:
        return 0
    for f in range((q0 >> 30) + 1, (q0 >> 29) + 1):
        if not q0 % f:
            return q0 // f
    return 0

def scan(values, ys, C, per, consume, g2=False, pivot=0, radius=0, verify=None):
    # per=0: sorted window scan. per>0: residues mod per, folded
    # distances in [0, per//2]; consume() False is a hit, a failed
    # verify (projection alias) resumes, budget spent returns 2.
    if per:
        half = per // 2
        B = sorted([v % per for v in values])
        n = len(B)
        df = list(map(sub, B, [0] + B))
        df[0] += per - B[-1]
        df = df * 2 + [0]
        B += [v + per for v in B]
    else:
        B = sorted(values)
        df = list(map(sub, B, [0] + B)) + [0]
    bl, br, acc = bisect_left, bisect_right, accumulate
    aliases = 0
    for y in ys:
        raw = (C - y) // 2 if g2 else C - y
        if pivot and (raw + radius) & 1:
            raw = C - raw
        if per:
            a = (raw - half) % per
            x = a + half
            i = bl(B, a, 0, n)
            j = i + n
            mid = bl(B, x, i, j)
        else:
            x = raw
            i = bl(B, x - radius)
            mid = bl(B, x, i)
            j = br(B, x + radius, mid)
        hit = False
        if mid < j:
            run = df[mid:j]
            run[0] = B[mid] - x
            hit = consume(acc(run)) is False
        if not hit and i < mid:
            run = df[mid:i:-1]
            run[0] = x - B[mid - 1]
            hit = consume(acc(run)) is False
        if hit:
            if verify is None or verify(raw):
                return True
            aliases += 1
            if aliases > 16:
                return 2
    return False

def folded(a, t, span, circle=True):
    d = span - 2 * t
    vals = a + [d] if d else a[:]
    vals.sort(reverse=True)
    m = len(vals)
    ln = max(1, m // 2 - 1 - (t * 3 <= span) - (t * 6 <= span))
    li, ri = vals[m - ln:], vals[:m - ln]
    sl, ssri, g2 = sum(li), -1, False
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
                scl = sum(cl)
                u0, u2 = sl * sl, scl * scl
                ssri, sscr = sumprod(ri, ri), sumprod(cr, cr)
                if u2 * (u0 + 1.57 * (ssri + ri[0] ** 2)) < \
                        4 * u0 * (u2 + 1.57 * (sscr + cr[0] ** 2)):
                    g2, li, ri, sl, ssri = True, cl, cr, scl, sscr
    div = 2 if g2 else 1
    # Unified omitted-weight pool: circular removes the largest
    # eligible right weight W0 into the pool, extract uses the
    # left pool directly; either way one pool weight is omitted
    # as W and projected modulo a compact divisor Q of W/div.
    # Pool weights are tried smallest first (narrower trial
    # division), W0 last as the wide-period fallback.
    W, Q, Wsort = 0, 0, 0
    if circle and m >= 27:
        B = (1 << (m - ln - 2)) // div
        c = 3229 if B <= 4096 else 1610 if B <= 8192 else 1413
        if ssri < 0:
            ssri = sumprod(ri, ri)
        gate = c * (ssri + ri[0] ** 2)
        lhs = 1600 * sl * sl
        W0 = 0
        if m >= 28 and t * 3 > span and lhs > gate:
            j = next((i for i, w in enumerate(ri) if not w % div), -1)
            if j >= 0 and ri[j] >= 1 << (m + 4):
                W0 = ri[j]
                ri = ri[:j] + ri[j + 1:]
        if W0:
            Wsort = W0
            pool = [w for w in reversed(li) if not w % div] + [W0]
            for w in pool:
                Q = compact_q(w // div)
                if Q:
                    W = w
                    break
            if not W:
                W = W0
            elif W != W0:
                li.remove(W)
                li.append(W0)
                li.sort(reverse=True)
                sl += W0 - W
        elif lhs * 10 > gate * 3:
            for w in reversed(li):
                if not w % div:
                    Q = compact_q(w // div)
                    if Q:
                        li.remove(w)
                        sl -= w
                        ln -= 1
                        W = Wsort = w
                        break
    q, factor = ri[0], 3 - div
    free = ri[1:]
    k = min((9 if m >= 31 else 7 if m <= 26 else 8) - bool(W), len(free))
    core, tail = free[len(free) - k:], free[:len(free) - k]
    cs = sum(core)
    if g2 and not cs & 1:
        odd = [w for w in tail if w & 1]
        if odd:
            tail.remove(odd[-1])
            core.append(odd[-1])
            cs += odd[-1]
    if W and m - 2 * ln - 1 - g2 >= 3:
        cand = [w for w in core if not w % div]
        if cand:
            w = cand[0]
            core.remove(w)
            li.append(w)
            li.sort(reverse=True)
            sl += w
            cs -= w
            ln += 1
    r = min(7 if W else 6, ln - 1)
    low, high = li[ln - r:], li[:ln - r]
    blow = sum(low) // div
    zsteps = carry(low, blow, factor)
    steps = carry(high[1:], sum(high) // div, factor)
    left = set()
    if W:
        Q0 = W // div
        Q = Q or Q0
        # Odd Q: left distances and probe displacements share a
        # parity, so period Q keeps the 2Q projection exact.
        per = Q if Q & 1 else 2 * Q
        H = list(accumulate(steps))
        Z = list(accumulate(zsteps))
        scan(Z, H, 0, per, left.update)
    else:
        upd = left.update
        for p in map(abs, accumulate(steps)):
            zsteps[0] = p + blow
            upd(accumulate(zsteps) if p >= blow
                else map(abs, accumulate(zsteps)))
    ts = sum(tail)
    reach, base = sl + cs + W, q - ts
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
    if Wsort and 2 * Wsort * Wsort > \
            sumprod(li, li) + sumprod(core, core) + W * W:
        ys.sort(key=lambda y: abs(abs(y) - Wsort))
    elif m >= 28 and t * 3 > span:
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
        tb = [s + pivot if s & 1 else s for s in sums]
    elif g2:
        p = ((cs + W - q + ts) // 2 + radius) & 1
        tb = [s for s in sums if s & 1 == p]
    else:
        tb = sums
    if W:
        Zset, half, P0 = set(Z), per // 2, 2 * Q0
        def verify(raw):
            for b in tb:
                D = b - raw
                if abs((D + half) % per - half) in left:
                    for u in (D, -D, D + P0, -D - P0):
                        if abs(u) <= radius and \
                                any(u - h in Zset for h in H):
                            return True
            return False
        res = scan(tb, ys, cs + W, per, left.isdisjoint,
                   g2, pivot, radius, verify)
        return folded(a, t, span, False) if res == 2 else res
    return scan(tb, ys, cs, 0, left.isdisjoint, g2, pivot, radius)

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
        bits, mask = (1 << (reach + 1)) - 1, (1 << (t + 1)) - 1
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
