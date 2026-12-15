"""Bit-exact Python versions of V8's Math.log and Math.exp.

V8 computes Math.log and Math.exp with its own fdlibm-derived code
(src/base/ieee754.cc), not the platform's C library. Bruno's search-bot
sampler weighs worlds with them, so a port that uses Python's math.log /
math.exp can differ in the last bit and, rarely, pick a different world.
These are the fdlibm / FreeBSD msun algorithms (e_log.c, e_exp.c), whose
licence is reproduced below. Agreement with node is checked on test
vectors by scripts/hearts_bench_port_fidelity.py (mathcheck).

  Copyright (C) 1993-2004 by Sun Microsystems, Inc. All rights reserved.
  Developed at SunSoft, a Sun Microsystems, Inc. business.
  Permission to use, copy, modify, and distribute this
  software is freely granted, provided that this notice
  is preserved.
"""
import struct

_pack = struct.Struct('<d').pack
_unpack = struct.Struct('<d').unpack
_q = struct.Struct('<Q')


def _words(x):
    b = _q.unpack(_pack(x))[0]
    return (b >> 32) & 0xFFFFFFFF, b & 0xFFFFFFFF


def _from_words(hi, lo):
    return _unpack(_q.pack(((hi & 0xFFFFFFFF) << 32) | (lo & 0xFFFFFFFF)))[0]


def _s32(v):
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v & 0x80000000 else v


_ln2_hi = 6.93147180369123816490e-01
_ln2_lo = 1.90821492927058770002e-10
_two54 = 1.80143985094819840000e+16
_Lg1 = 6.666666666666735130e-01
_Lg2 = 3.999999999940941908e-01
_Lg3 = 2.857142874366239149e-01
_Lg4 = 2.222219843214978396e-01
_Lg5 = 1.818357216161805012e-01
_Lg6 = 1.531383769920937332e-01
_Lg7 = 1.479819860511658591e-01


def log(x):
    hx, lx = _words(x)
    hx = _s32(hx)
    k = 0
    if hx < 0x00100000:
        if ((hx & 0x7fffffff) | lx) == 0:
            return float('-inf')
        if hx < 0:
            return float('nan')
        k -= 54
        x *= _two54
        hx = _s32(_words(x)[0])
    if hx >= 0x7ff00000:
        return x + x
    k += (hx >> 20) - 1023
    hx &= 0x000fffff
    i = (hx + 0x95f64) & 0x100000
    x = _from_words(hx | (i ^ 0x3ff00000), _words(x)[1])
    k += (i >> 20)
    f = x - 1.0
    if (0x000fffff & (2 + hx)) < 3:
        if f == 0.0:
            if k == 0:
                return 0.0
            dk = float(k)
            return dk * _ln2_hi + dk * _ln2_lo
        R = f * f * (0.5 - 0.33333333333333333 * f)
        if k == 0:
            return f - R
        dk = float(k)
        return dk * _ln2_hi - ((R - dk * _ln2_lo) - f)
    s = f / (2.0 + f)
    dk = float(k)
    z = s * s
    i = hx - 0x6147a
    w = z * z
    j = 0x6b851 - hx
    t1 = w * (_Lg2 + w * (_Lg4 + w * _Lg6))
    t2 = z * (_Lg1 + w * (_Lg3 + w * (_Lg5 + w * _Lg7)))
    i |= j
    R = t2 + t1
    if i > 0:
        hfsq = 0.5 * f * f
        if k == 0:
            return f - (hfsq - s * (hfsq + R))
        return dk * _ln2_hi - ((hfsq - (s * (hfsq + R) + dk * _ln2_lo)) - f)
    if k == 0:
        return f - s * (f - R)
    return dk * _ln2_hi - ((s * (f - R) - dk * _ln2_lo) - f)


_halF = (0.5, -0.5)
_o_threshold = 7.09782712893383973096e+02
_u_threshold = -7.45133219101941108420e+02
_ln2HI = (6.93147180369123816490e-01, -6.93147180369123816490e-01)
_ln2LO = (1.90821492927058770002e-10, -1.90821492927058770002e-10)
_invln2 = 1.44269504088896338700e+00
_P1 = 1.66666666666666019037e-01
_P2 = -2.77777777770155933842e-03
_P3 = 6.61375632143793436117e-05
_P4 = -1.65339022054652515390e-06
_P5 = 4.13813679705723846039e-08
_twom1000 = 9.33263618503218878990e-302
_huge = 1.0e+300
_TWO1023 = float.fromhex("0x1p1023")


def exp(x):
    hx, lx = _words(x)
    xsb = (hx >> 31) & 1
    hx &= 0x7fffffff
    hi = lo = 0.0
    k = 0
    if hx >= 0x40862E42:
        if hx >= 0x7ff00000:
            if ((hx & 0xfffff) | lx) != 0:
                return x + x
            return x if xsb == 0 else 0.0
        if x > _o_threshold:
            return float('inf')
        if x < _u_threshold:
            return 0.0
    if hx > 0x3fd62e42:
        if hx < 0x3FF0A2B2:
            hi = x - _ln2HI[xsb]
            lo = _ln2LO[xsb]
            k = 1 - xsb - xsb
        else:
            k = int(_invln2 * x + _halF[xsb])
            t = float(k)
            hi = x - t * _ln2HI[0]
            lo = t * _ln2LO[0]
        x = hi - lo
    elif hx < 0x3e300000:
        if _huge + x > 1.0:
            return 1.0 + x
    else:
        k = 0
    t = x * x
    if k >= -1021:
        twopk = _from_words(0x3ff00000 + (k << 20), 0)
    else:
        twopk = _from_words(0x3ff00000 + ((k + 1000) << 20), 0)
    c = x - t * (_P1 + t * (_P2 + t * (_P3 + t * (_P4 + t * _P5))))
    if k == 0:
        return 1.0 - ((x * c) / (c - 2.0) - x)
    y = 1.0 - ((lo - (x * c) / (2.0 - c)) - hi)
    if k >= -1021:
        if k == 1024:
            return y * 2.0 * _TWO1023
        return y * twopk
    return y * twopk * _twom1000
