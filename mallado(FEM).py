
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


# Solucion exacta y termino fuente
def exacta(x, y):
    return np.sin(np.pi * x) * np.sin(np.pi * y)


def resolver_fem(n):
    # Construccion de la malla
    xy = np.array([
        (i / n, j / n)
        for j in range(n + 1)
        for i in range(n + 1)
    ])

    tri = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            tri.append((a, a + 1, a + n + 2))
            tri.append((a, a + n + 2, a + n + 1))

    tri = np.array(tri)
    N = len(xy)

    K = lil_matrix((N, N))
    F = np.zeros(N)

    # Cuadratura triangular de siete puntos (Dunavant, grado 5)
    puntos = np.array([
        [1/3, 1/3, 1/3],
        [0.059715871789770, 0.470142064105115, 0.470142064105115],
        [0.470142064105115, 0.059715871789770, 0.470142064105115],
        [0.470142064105115, 0.470142064105115, 0.059715871789770],
        [0.797426985353087, 0.101286507323456, 0.101286507323456],
        [0.101286507323456, 0.797426985353087, 0.101286507323456],
        [0.101286507323456, 0.101286507323456, 0.797426985353087]
    ])

    pesos = np.array([
        0.225,
        0.132394152788506,
        0.132394152788506,
        0.132394152788506,
        0.125939180544827,
        0.125939180544827,
        0.125939180544827
    ])

    for t in tri:
        p = xy[t]
        x, y = p[:, 0], p[:, 1]

        area = abs(
            (x[1] - x[0]) * (y[2] - y[0])
            - (x[2] - x[0]) * (y[1] - y[0])
        ) / 2

        grad = np.array([
            [y[1] - y[2], x[2] - x[1]],
            [y[2] - y[0], x[0] - x[2]],
            [y[0] - y[1], x[1] - x[0]]
        ]) / (2 * area)

        Kl = area * (grad @ grad.T)
        Fl = np.zeros(3)

        for lam, peso in zip(puntos, pesos):
            xp, yp = lam @ x, lam @ y
            f = 2 * np.pi**2 * exacta(xp, yp)
            Fl += area * peso * f * lam

        for i in range(3):
            F[t[i]] += Fl[i]
            for j in range(3):
                K[t[i], t[j]] += Kl[i, j]

    # Condiciones de frontera: u = 0
    interior = np.array([
        j * (n + 1) + i
        for j in range(1, n)
        for i in range(1, n)
    ])

    U = np.zeros(N)
    A = K.tocsr()
    U[interior] = spsolve(
        A[interior, :][:, interior],
        F[interior]
    )

    return xy, tri, U


# Resolver para distintas mallas y calcular el error L2
niveles = [4, 8, 16, 32, 64]
datos = []

# Regla de siete puntos para integrar tambien el error L2
puntos_l2 = np.array([
    [1/3, 1/3, 1/3],
    [0.059715871789770, 0.470142064105115, 0.470142064105115],
    [0.470142064105115, 0.059715871789770, 0.470142064105115],
    [0.470142064105115, 0.470142064105115, 0.059715871789770],
    [0.797426985353087, 0.101286507323456, 0.101286507323456],
    [0.101286507323456, 0.797426985353087, 0.101286507323456],
    [0.101286507323456, 0.101286507323456, 0.797426985353087]
])

pesos_l2 = np.array([
    0.225,
    0.132394152788506,
    0.132394152788506,
    0.132394152788506,
    0.125939180544827,
    0.125939180544827,
    0.125939180544827
])

for n in niveles:
    xy, tri, U = resolver_fem(n)
    error_nodal = np.abs(exacta(xy[:, 0], xy[:, 1]) - U)

    # Error L2: sqrt(integral_Omega |u exacta - u FEM|^2 dA)
    error_l2_cuadrado = 0.0

    for t in tri:
        p_tri = xy[t]
        x_tri, y_tri = p_tri[:, 0], p_tri[:, 1]

        area = abs(
            (x_tri[1] - x_tri[0]) * (y_tri[2] - y_tri[0])
            - (x_tri[2] - x_tri[0]) * (y_tri[1] - y_tri[0])
        ) / 2

        U_local = U[t]

        for lam, peso in zip(puntos_l2, pesos_l2):
            xq, yq = lam @ x_tri, lam @ y_tri
            u_exacta_q = exacta(xq, yq)
            u_fem_q = lam @ U_local

            error_l2_cuadrado += (
                area * peso * (u_exacta_q - u_fem_q)**2
            )

    error_l2 = np.sqrt(error_l2_cuadrado)
    datos.append((n, xy, tri, U, error_nodal, error_l2))

    print(
        f"n = {n:2d} | error maximo nodal = {np.max(error_nodal):.6e} "
        f"| error L2 = {error_l2:.6e}"
    )


# Malla fina para representar la solucion exacta
g = np.linspace(0, 1, 80)
GX, GY = np.meshgrid(g, g)
GZ = exacta(GX, GY)


# 1. SOLUCION EXACTA Y APROXIMACION EN 2D
fig, axs = plt.subplots(
    2, 3, figsize=(13, 7), constrained_layout=True
)

for ax, (n, xy, tri, U, err, error_l2) in zip(axs.flat, datos):
    ids = np.where(np.isclose(xy[:, 1], 0.5))[0]
    ids = ids[np.argsort(xy[ids, 0])]
    x = xy[ids, 0]

    # Solucion exacta
    x_fino = np.linspace(0, 1, 200)
    ax.plot(
        x_fino, exacta(x_fino, 0.5),
        label="Exacta", linewidth=2
    )

    # Aproximacion FEM en los nodos de la malla
    ax.plot(x, U[ids], "o--", markersize=3, label="FEM")

    ax.set_title(f"n = {n}")
    ax.set_xlabel("x")
    ax.set_ylabel("u(x, 0.5)")
    ax.grid()
    ax.legend(fontsize=8, loc="best")

axs.flat[-1].axis("off")
fig.suptitle("Solucion exacta y aproximacion FEM en 2D")
plt.show()


# 2. SOLUCION EXACTA Y APROXIMACION EN 3D
fig = plt.figure(figsize=(13, 15), constrained_layout=True)

for k, (n, xy, tri, U, err, error_l2) in enumerate(datos):
    # Solucion exacta
    ax1 = fig.add_subplot(5, 2, 2 * k + 1, projection="3d")
    ax1.plot_surface(GX, GY, GZ, cmap="viridis", edgecolor="none")
    ax1.set_title(f"Solucion exacta (n = {n})")
    ax1.set_zlim(0, 1)

    # Aproximacion FEM
    ax2 = fig.add_subplot(5, 2, 2 * k + 2, projection="3d")
    ax2.plot_trisurf(
        xy[:, 0], xy[:, 1], U,
        triangles=tri, cmap="viridis"
    )
    ax2.set_title(f"Aproximacion FEM (n = {n})")
    ax2.set_zlim(0, 1)

    for ax in (ax1, ax2):
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("u")
        ax.view_init(elev=25, azim=-60)

fig.suptitle("Comparacion de superficies para distintas mallas")
plt.show()


# 3. CONVERGENCIA DEL ERROR L2: COORDENADAS TEORICAS h Y E_L2
n_valores = np.array([n for n, xy, tri, U, err, error_l2 in datos])
errores_l2 = np.array([error_l2 for n, xy, tri, U, err, error_l2 in datos])

# Tamano caracteristico de la malla
h = 1.0 / n_valores

# Ordenar por h ascendente
orden = np.argsort(h)
h = h[orden]
errores_l2 = errores_l2[orden]

# Referencia de orden dos: E_L2 = C*h^2
C = errores_l2[0] / h[0]**2
error_teorico = C * h**2

plt.figure(figsize=(8, 5))

plt.loglog(
    h, errores_l2, "o-",
    linewidth=2, markersize=6,
    label="Error L2 calculado (FEM)"
)


plt.xlabel(r"$h=1/n$")
plt.ylabel(r"$E_{L^2}$")
plt.title(r"Convergencia del error $L^2$ para elementos finitos $P_1$")
plt.grid(True, which="both", linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()


# 4. ERROR ABSOLUTO EN 3D
fig = plt.figure(figsize=(13, 10), constrained_layout=True)

for k, (n, xy, tri, U, err, error_l2) in enumerate(datos, 1):
    ax = fig.add_subplot(2, 3, k, projection="3d")
    ax.plot_trisurf(
        xy[:, 0], xy[:, 1], err,
        triangles=tri, cmap="inferno"
    )
    ax.set_title(f"Error absoluto nodal (n = {n})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Error absoluto")
    ax.view_init(elev=25, azim=-60)

fig.suptitle("Error absoluto nodal en 3D para distintas mallas")
plt.show()
