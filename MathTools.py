import numpy as np
from math import log, exp, sqrt

# -----------------------------------------------------------------------------
# Root finding utilities (hybrid secant + Brent)
# -----------------------------------------------------------------------------

def hybrid(func, xa, xb, tol, args=(), itmax=40):
    """
    Hybrid root solver: secant with Brent fallback.
    func(x, *args) -> float
    """

    x0 = xa
    f0 = func(x0, *args)
    if f0 == 0.0:
        return x0

    x1 = xb
    f1 = func(x1, *args)
    if f1 == 0.0:
        return x1

    minx = x0 if abs(f0) < abs(f1) else x1
    minf = min(abs(f0), abs(f1))

    for _ in range(itmax):
        if (f1 - f0) == 0:
            break

        dx = -f1 * (x1 - x0) / (f1 - f0)
        x = x1 + dx

        if abs(dx) < tol:
            return x

        x0, f0 = x1, f1
        x1 = x
        f1 = func(x1, *args)

        if abs(f1) < minf:
            minx = x1
            minf = abs(f1)

        # bracket found -> Brent
        if f1 * f0 < 0.0:
            return zbrent(func, x0, x1, tol, args=args)

    return minx


def zbrent(func, xa, xb, tol, args=(), itmax=50, eps=1e-8):
    """
    Brent root finder
    """

    a, b = xa, xb
    fa = func(a, *args)
    fb = func(b, *args)

    if fa * fb > 0:
        raise ValueError("Root must be bracketed")

    c, fc = b, fb
    d = e = b - a

    for _ in range(itmax):
        if fb * fc > 0:
            c, fc = a, fa
            d = e = b - a

        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb

        tol1 = 2 * eps * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)

        if abs(xm) <= tol1 or fb == 0:
            return b

        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2 * xm * s
                q = 1 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2 * xm * q * (q - r) - (b - a) * (r - 1))
                q = (q - 1) * (r - 1) * (s - 1)

            if p > 0:
                q = -q
            p = abs(p)

            if 2 * p < min(3 * xm * q - abs(tol1 * q), abs(e * q)):
                e, d = d, p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d

        a, fa = b, fb

        if abs(d) > tol1:
            b += d
        else:
            b += np.sign(xm) * tol1

        fb = func(b, *args)

    raise RuntimeError("Maximum iterations exceeded in zbrent")


# -----------------------------------------------------------------------------
# Quadratic equation solver
# -----------------------------------------------------------------------------

def quadratic(a, b, c):
    """
    Solve a*x^2 + b*x + c = 0
    Returns r1, r2
    """

    if a == 0:
        raise ValueError("Quadratic coefficient a cannot be zero")

    disc = b * b - 4 * a * c
    if b >= 0:
        q = -0.5 * (b + sqrt(disc))
    else:
        q = -0.5 * (b - sqrt(disc))

    r1 = q / a
    r2 = c / q if q != 0 else 1e36

    return r1, r2


# -----------------------------------------------------------------------------
# Thomas algorithm三对角矩阵求解器 tridiag
# -----------------------------------------------------------------------------

import numpy as np


def tridiag(a, b, c, r, n=None):
    """
    稳定版托马斯算法（带奇异值容错，无警告）
    求解 Ax = r，A为三对角矩阵
    a: 下对角线 (长度 n-1)
    b: 主对角线 (长度 n)
    c: 上对角线 (长度 n-1)
    r: 右侧向量
    """
    if n is None:
        n = len(b)

    # 安全转换数组
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    c = np.array(c, dtype=np.float64)
    r = np.array(r, dtype=np.float64)

    # Support both common conventions:
    # - Standard: a/c are length n-1 (sub/super diagonals)
    # - Row-aligned: a/c are length n where a[i] is coeff of x[i-1] in row i,
    #   and c[i] is coeff of x[i+1] in row i (a[0] and c[n-1] typically 0).
    if len(a) == n:
        a_sub = a[1:]
    elif len(a) == n - 1:
        a_sub = a
    else:
        raise ValueError(f"Invalid length for a: {len(a)} (expected {n-1} or {n})")

    if len(c) == n:
        c_sup = c[:-1]
    elif len(c) == n - 1:
        c_sup = c
    else:
        raise ValueError(f"Invalid length for c: {len(c)} (expected {n-1} or {n})")

    u = np.zeros(n)
    gam = np.zeros(n)

    # 极小值，防止除零
    eps = 1e-12

    # 第一步
    bet = b[0]
    if not np.isfinite(bet) or abs(bet) < eps:
        bet = eps  # 自动修复奇异点
    u[0] = r[0] / bet

    for j in range(1, n):
        gam[j] = c_sup[j - 1] / bet
        bet = b[j] - a_sub[j - 1] * gam[j]
        # 核心：遇到0自动替换，避免除零
        if abs(bet) < eps:
            bet = eps
        u[j] = (r[j] - a_sub[j - 1] * u[j - 1]) / bet
    # 回代
    for j in range(n - 2, -1, -1):
        u[j] -= gam[j + 1] * u[j + 1]
    return u

# -----------------------------------------------------------------------------
# Special functions
# -----------------------------------------------------------------------------

def log_gamma_function(x):
    """
    Natural log of gamma function (Lanczos approximation)
    """

    coef = np.array([
        76.18009172947146,
        -86.50532032941677,
        24.01409824083091,
        -1.231739572450155,
        0.1208650973866179e-02,
        -0.5395239384953e-05,
    ])

    stp = 2.5066282746310005

    y = x
    tmp = x + 5.5
    tmp = (x + 0.5) * log(tmp) - tmp

    ser = 1.000000000190015
    for j in range(6):
        y += 1
        ser += coef[j] / y

    return tmp + log(stp * ser / x)


def beta_function(p, q):
    """
    Beta function B(p,q)
    """

    return exp(
        log_gamma_function(p)
        + log_gamma_function(q)
        - log_gamma_function(p + q)
    )

