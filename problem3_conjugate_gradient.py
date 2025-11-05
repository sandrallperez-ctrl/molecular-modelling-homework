import numpy as np
import matplotlib.pyplot as plt

# Potential function (Himmelblau function with four local minima)
def V(xy):
    x, y = xy
    return (x*x + y - 11)**2 + (x + y*y - 7)**2

# Gradient of the potential
def gradV(xy):
    x, y = xy
    dVdx = 4*x*(x*x + y - 11) + 2*(x + y*y - 7)
    dVdy = 2*(x*x + y - 11) + 4*y*(x + y*y - 7)
    return np.array([dVdx, dVdy])

# Conjugate Gradient (Polak–Ribiere) minimization with backtracking line search
def cg_minimize(x0, max_iters=1000, gtol=1e-8, alpha0=1.0, c1=1e-4, tau=0.5):
    x = x0.copy().astype(float)
    g = gradV(x)
    d = -g
    Vx = V(x)
    k = 0
    while k < max_iters and np.linalg.norm(g) > gtol:
        alpha = alpha0
        gTd = np.dot(g, d)
        if gTd >= 0:
            d = -g
            gTd = -np.dot(g, g)
        while True:
            x_new = x + alpha * d
            V_new = V(x_new)
            if V_new <= Vx + c1 * alpha * gTd:
                break
            alpha *= tau
            if alpha < 1e-12:
                d = -g
                alpha = alpha0
                break
        x, Vx = x_new, V_new
        g_new = gradV(x)
        beta = max(0.0, np.dot(g_new, g_new - g) / (np.dot(g, g) + 1e-20))
        d = -g_new + beta * d
        g = g_new
        k += 1
    return x, Vx

# Multi-start search to identify all local minima
def find_all_minima(n_starts=400, domain=[(-6,6),(-6,6)], tol_merge=1e-4):
    minima = []
    rng = np.random.RandomState(7)
    for _ in range(n_starts):
        x0 = np.array([rng.uniform(*domain[0]), rng.uniform(*domain[1])])
        xm, Vm = cg_minimize(x0)
        merged = False
        for m in minima:
            if np.linalg.norm(xm - m["x"]) < tol_merge:
                merged = True
                break
        if not merged:
            minima.append({"x": xm, "V": Vm})
    minima.sort(key=lambda d: d["V"])
    return minima

# Run the multi-start Conjugate Gradient minimization
if __name__ == "__main__":
    minima = find_all_minima()
    for i, m in enumerate(minima, start=1):
        print(f"Minimum {i}: x={m['x'][0]:.6f}, y={m['x'][1]:.6f}, V={m['V']:.6f}")
    print(f"\nGlobal minimum: {minima[0]}")
