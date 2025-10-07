"""
Demonstrasi pemecahan sistem non-linear:
 f1(x,y) = x^2 + x*y - 10 = 0
 f2(x,y) = y + 3*x*y^2 - 57 = 0

Implementasi:
 - Iterasi titik tetap: Jacobi & Seidel (kombinasi g1/g2 sesuai NIMx)
 - Newton-Raphson (analitik Jacobian)
 - Secant (Broyden rank-1 update) dengan inisialisasi Jacobian numerik

"""
import math
import numpy as np
import csv
import os

# ---------- Sistem fungsi ----------
def f_vec(xy):
    x, y = float(xy[0]), float(xy[1])
    return np.array([x**2 + x*y - 10.0,
                     y + 3.0*x*y**2 - 57.0], dtype=float)

# ---------- Fungsi iterasi (g) ----------
def g1A(x,y):
    denom = (x + y)
    return 10.0 / denom if denom != 0 else float('nan')

def g2A(x,y):
    denom = (1.0 + 3.0*x*y)
    return 57.0 / denom if denom != 0 else float('nan')

def g1B(x,y):
    val = 10.0 - x*y
    return math.sqrt(val) if val >= 0 else float('nan')

def g2B(x,y):
    denom = 3.0 * x
    if denom == 0:
        return float('nan')
    val = (57.0 - y) / denom
    return math.sqrt(val) if isinstance(val, (int,float)) and val >= 0 else float('nan')

# ---------- Iterasi Jacobi ----------
def iterate_jacobi(g1, g2, x0, y0, tol=1e-6, maxit=200):
    x, y = float(x0), float(y0)
    history = []
    for k in range(maxit):
        x_new = g1(x,y)
        y_new = g2(x,y)
        dx, dy = abs(x_new - x), abs(y_new - y)
        history.append((k, x_new, y_new, dx, dy))
        x, y = x_new, y_new
        if any(map(lambda v: (v is None) or (not np.isfinite(v)), (x,y))):
            return history, False, 'Diverged (NaN/Inf)'
        if dx < tol and dy < tol:
            return history, True, 'Converged'
    return history, False, 'MaxIter'

# ---------- Iterasi Seidel ----------
def iterate_seidel(g1, g2, x0, y0, tol=1e-6, maxit=200):
    x, y = float(x0), float(y0)
    history = []
    for k in range(maxit):
        x_new = g1(x,y)
        y_new = g2(x_new,y)
        dx, dy = abs(x_new - x), abs(y_new - y)
        history.append((k, x_new, y_new, dx, dy))
        x, y = x_new, y_new
        if any(map(lambda v: (v is None) or (not np.isfinite(v)), (x,y))):
            return history, False, 'Diverged (NaN/Inf)'
        if dx < tol and dy < tol:
            return history, True, 'Converged'
    return history, False, 'MaxIter'

# ---------- Newton-Raphson (sistem 2x2) ----------
def newton_system(x0, y0, tol=1e-6, maxit=200):
    x, y = float(x0), float(y0)
    history = []
    for k in range(maxit):
        F = f_vec((x,y))
        J = np.array([[2.0*x + y, x],
                      [3.0*(y**2), 1.0 + 6.0*x*y]], dtype=float)
        try:
            delta = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            return history, False, 'Jacobian singular'
        x_new, y_new = x + delta[0], y + delta[1]
        dx, dy = abs(x_new - x), abs(y_new - y)
        history.append((k, x_new, y_new, dx, dy, np.linalg.norm(F, ord=2)))
        x, y = x_new, y_new
        if dx < tol and dy < tol:
            return history, True, 'Converged'
    return history, False, 'MaxIter'

# ---------- Numeric jacobian ----------
def numeric_jacobian(xy, h=1e-8):
    xy = np.array(xy, dtype=float)
    J = np.zeros((2,2), dtype=float)
    f0 = f_vec(xy)
    for i in range(2):
        dx = np.zeros(2, dtype=float); dx[i] = h
        J[:,i] = (f_vec(xy + dx) - f0) / h
    return J

# ---------- Broyden (secant multivariat) ----------
def broyden_system_fd(x0, y0, x1=None, y1=None, tol=1e-6, maxit=200):
    x_prev = np.array([x0, y0], dtype=float)
    if x1 is None or y1 is None:
        x_curr = x_prev + np.array([0.1, -0.1], dtype=float)
    else:
        x_curr = np.array([x1, y1], dtype=float)
    B = numeric_jacobian(x_curr)
    history = []
    for k in range(maxit):
        try:
            delta = np.linalg.solve(B, -f_vec(x_curr))
        except np.linalg.LinAlgError:
            return history, False, f'Approx-jacobian singular at iter {k}'
        x_new = x_curr + delta
        dx_inf = np.linalg.norm(x_new - x_curr, ord=np.inf)
        history.append((k, float(x_new[0]), float(x_new[1]), float(dx_inf), float(np.linalg.norm(f_vec(x_new), ord=2))))
        if dx_inf < tol:
            return history, True, 'Converged'
        s = x_new - x_curr
        yvec = f_vec(x_new) - f_vec(x_curr)
        Bs = B @ s
        denom = s @ s
        if denom != 0:
            B = B + np.outer((yvec - Bs), s) / denom
        x_prev = x_curr.copy()
        x_curr = x_new.copy()
    return history, False, 'MaxIter'

# ---------- Menyimpan CSV ----------
def save_history_csv(hist, filename, header):
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in hist:
            writer.writerow(row)

# ---------- NIMx -> pasangan g ----------
def get_g_pair_for_nimx(nimx):
    mapping = {
        0: (g1A, g2A, "g1A", "g2A"),
        1: (g1A, g2B, "g1A", "g2B"),
        2: (g2A, g1B, "g2A", "g1B"),
        3: (g1B, g2B, "g1B", "g2B"),
    }
    return mapping[nimx % 4]

# ---------- Demo ----------
def run_demo(nim_str="21120123130096", x0=1.5, y0=3.5, tol=1e-6, maxit=200, save_csv=True):
    # compute NIMx
    last_two = int(nim_str[-2:])
    nimx = last_two % 4
    g1, g2, g1_name, g2_name = get_g_pair_for_nimx(nimx)
    print(f"NIM: {nim_str} -> last_two={last_two}, NIMx={nimx}")
    print(f"Using iteration pair: {g1_name}, {g2_name}")
    print(f"Initial guess: x0={x0}, y0={y0}, tol={tol}\n")

    results = {}

    # Jacobi
    jac_hist, jac_conv, jac_msg = iterate_jacobi(g1, g2, x0, y0, tol=tol, maxit=maxit)
    print("Jacobi: ", "Converged" if jac_conv else "Not converged", ", msg=", jac_msg, ", iters=", len(jac_hist))
    if jac_hist:
        print("  last:", jac_hist[-1])
    results['jacobi'] = (jac_hist, jac_conv, jac_msg)

    # Seidel
    sei_hist, sei_conv, sei_msg = iterate_seidel(g1, g2, x0, y0, tol=tol, maxit=maxit)
    print("Seidel: ", "Converged" if sei_conv else "Not converged", ", msg=", sei_msg, ", iters=", len(sei_hist))
    if sei_hist:
        print("  last:", sei_hist[-1])
    results['seidel'] = (sei_hist, sei_conv, sei_msg)

    # Newton
    newt_hist, newt_conv, newt_msg = newton_system(x0, y0, tol=tol, maxit=maxit)
    print("Newton-Raphson: ", "Converged" if newt_conv else "Not converged", ", msg=", newt_msg, ", iters=", len(newt_hist))
    if newt_hist:
        print("  last:", newt_hist[-1])
    results['newton'] = (newt_hist, newt_conv, newt_msg)

    # Broyden (secant)
    broy_hist, broy_conv, broy_msg = broyden_system_fd(x0, y0, tol=tol, maxit=maxit)
    print("Broyden (secant): ", "Converged" if broy_conv else "Not converged", ", msg=", broy_msg, ", iters=", len(broy_hist))
    if broy_hist:
        print("  last:", broy_hist[-1])
    results['broyden'] = (broy_hist, broy_conv, broy_msg)

    if save_csv:
        base_dir = "results_nonlinear_demo"
        os.makedirs(base_dir, exist_ok=True)
        save_history_csv(jac_hist, os.path.join(base_dir, f"jacobi_{g1_name}_{g2_name}.csv"),
                         ["iter","x","y","deltaX","deltaY"])
        save_history_csv(sei_hist, os.path.join(base_dir, f"seidel_{g1_name}_{g2_name}.csv"),
                         ["iter","x","y","deltaX","deltaY"])
        save_history_csv(newt_hist, os.path.join(base_dir, "newton.csv"),
                         ["iter","x","y","deltaX","deltaY","normF"])
        save_history_csv(broy_hist, os.path.join(base_dir, "broyden.csv"),
                         ["iter","x","y","infDelta","normF"])
        print(f"\nSaved iteration histories to folder: {base_dir}")

    return results

if __name__ == "__main__":
    NIM = "21120123130096"
    x0, y0 = 1.5, 3.5
    tol = 1e-6
    maxit = 200

    results = run_demo(nim_str=NIM, x0=x0, y0=y0, tol=tol, maxit=maxit, save_csv=True)

    print("\nRingkasan akhir (nilai terakhir tiap metode jika ada):")
    for key, (hist, conv, msg) in results.items():
        last = hist[-1] if hist else None
        print(f" - {key}: converged={conv}, msg={msg}, last={last}")