import numpy as np


def soft(x, gain=1.0):
    y = x * gain
    exp = np.exp(np.clip(y - y.max(1, keepdims=True), -32, 0))
    return exp / np.maximum(1e-15, exp.sum(1, keepdims=True))


def rr(x, k=1.0):
    p = np.argsort(-x, axis=1, kind="stable")
    a = np.zeros_like(x, "f")
    np.put_along_axis(a, p, k / (k + np.arange(x.shape[1], dtype="f")), 1)
    return a


def rnorm(x, k=1.0):
    t = rr(x, k)
    return t / t.sum(1, keepdims=True)


def recipes(x):
    # A forecast of a recorded active equals coverage times a conditional response.
    # log(sigmoid) is bounded above, so strong response evidence cannot mask absent coverage.
    import numpy as np

    a = x["full_lambda"]
    b = x["full_binary"]
    s = x["full_signed"]
    assay = x["full_assay"]
    c = x["full_focus"]
    xe = x["full_xe"]
    e = np.logaddexp(0.0, -s)

    p = 0.37 * soft(b, 1.25) + 0.23 * soft(a, 1.4) + 0.23 * soft(c, 1.25) + 0.17 * rnorm(xe, 1.0)
    yield "supported", 0.78 * p + 0.22 * soft(assay - 0.80 * e, 1.35)
