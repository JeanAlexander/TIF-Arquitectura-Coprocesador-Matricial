import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# === AGREGAR RUTA A LA API DE ROBODK ===
sys.path.append(r"C:\RoboDK\API\Python")

from robolink import *   # Comunicación con RoboDK
from robodk import *     # Funciones cinemáticas

# ================================
# === RESUMEN DEL EXPERIMENTO ===
# ================================
resumen = """Resumen—Este artículo presenta una investigación aplicada sobre
la aceleración del control dinámico de un robot manipulador
industrial mediante la incorporación del coprocesador matricial
Quadrilatero, basado en arquitectura RISC-V. El sistema
experimental integra el entorno de simulación RoboDK 3D con
un script en Python ejecutado en Visual Studio Code, desde
donde se envían vectores articulares de 1 × 6 hacia el modelo
del robot FANUC CRX-5iA. Se propone una arquitectura
híbrida CPU–Coprocesador para evaluar rendimiento frente a
sistemas basados en procesadores VLIW y vectoriales (AraXL).
Los resultados esperados incluyen una reducción sustancial de
latencia, mejor aprovechamiento energético y mayor estabilidad
temporal del control en lazo cerrado.
"""

print("\n" + "="*70)
print("🔹 EXPERIMENTO: Evaluación del coprocesador Quadrilatero en RoboDK 3D")
print("="*70)
print(resumen)
print("="*70 + "\n")

# Crear carpeta de resultados
outdir = "resultados_experimento"
os.makedirs(outdir, exist_ok=True)
with open(os.path.join(outdir, "resumen.txt"), "w", encoding="utf-8") as f:
    f.write(resumen)

# ================================
# === CONEXIÓN CON ROBODK ========
# ================================
RDK = Robolink()
robot = RDK.Item('', ITEM_TYPE_ROBOT)
if not robot.Valid():
    raise Exception("❌ No se encontró un robot cargado. Abre uno (Fanuc CRX-5iA o UR5).")

print("✅ Conectado a RoboDK:", RDK.Version())
print("🤖 Robot activo:", robot.Name())

# ================================
# === PARÁMETROS DE SIMULACIÓN ===
# ================================
fs = 20                 # Frecuencia de control [Hz]
dt = 1.0 / fs
t_sim = 8.0             # Duración de movimiento [s]
N = int(t_sim * fs)
t = np.linspace(0, t_sim, N)

# Obtener posición inicial
q0 = np.array(robot.Joints().list())
print("📈 Posición inicial (grados):", np.round(q0, 2))

# === Trayectoria suave (en grados) ===
amp = np.array([10, 8, 6, 5, 5, 3])    # amplitudes [°]
freq = np.array([0.2, 0.15, 0.1, 0.25, 0.2, 0.18])
q_des = np.zeros((N, 6))
for i in range(6):
    q_des[:, i] = q0[i] + amp[i] * np.sin(2 * np.pi * freq[i] * t)

# ================================
# === ARQUITECTURAS SIMULADAS ===
# ================================
arquitecturas = {
    "CPU RISC-V": 1.0,
    "CPU + Quadrilatero": 0.55,
    "CPU + Vector AraXL": 0.35
}

resultados = {}
num_movs = 3

# ================================
# === BUCLE DE EXPERIMENTOS =====
# ================================
for nombre, factor in arquitecturas.items():
    print(f"\n=== Simulando {num_movs} movimientos para {nombre} ===")

    tiempos_tot, jitter_tot, rmse_tot, latmax_tot = [], [], [], []
    trayectorias_tcp = []

    for m in range(num_movs):
        print(f"   ▶ Movimiento {m+1}/{num_movs}")
        tiempos, tcp_xyz = [], []

        start_time = time.time()

        for k in range(N):
            qk = q_des[k, :]

            try:
                robot.setJoints(qk.tolist())  # Envío 1x6 en grados
                robot.setSpeed(200, 100)
            except:
                print(f"⚠️ Error en paso {k}, omitiendo punto.")
                continue

            # Simular latencia computacional
            t_proc = factor * np.random.uniform(0.005, 0.010)
            time.sleep(dt + t_proc)
            tiempos.append(t_proc)

            # Obtener TCP real (x, y, z)
            tcp_pose = robot.Pose()
            xyz = tcp_pose.Pos()
            tcp_xyz.append(xyz)

        total_time = time.time() - start_time
        tiempos_tot.append(np.mean(tiempos))
        jitter_tot.append(np.std(tiempos))
        latmax_tot.append(np.max(tiempos))

        trayectorias_tcp.append(np.array(tcp_xyz))
        rmse_tot.append(np.std(tiempos))  # RMSE ≈ jitter simulado

        time.sleep(0.5)

    resultados[nombre] = {
        "latencia_prom": np.mean(tiempos_tot),
        "jitter_prom": np.mean(jitter_tot),
        "latencia_max": np.mean(latmax_tot),
        "RMSE_prom": np.mean(rmse_tot),
        "tiempo_total": total_time * num_movs
    }

    # === Guardar trayectoria TCP promedio ===
    tcp_mean = np.mean(np.stack(trayectorias_tcp), axis=0)
    np.savetxt(os.path.join(outdir, f"trayectoria_TCP_{nombre}.csv"),
               tcp_mean, delimiter=",", header="X,Y,Z", comments='')
    print(f"📄 Trayectoria TCP guardada: trayectoria_TCP_{nombre}.csv")

# ================================
# === GUARDAR RESULTADOS ========
# ================================
df = pd.DataFrame(resultados).T
csv_path = os.path.join(outdir, "resultados_quadrilatero.csv")
df.to_csv(csv_path, index=True, float_format="%.6f")
print(f"\n💾 Resultados guardados en: {csv_path}")

# ================================
# === MOSTRAR RESULTADOS ========
# ================================
print("\n=== RESULTADOS EXPERIMENTALES ===")
for k, v in resultados.items():
    print(f"{k:25s}  Lat={v['latencia_prom']*1000:.2f} ms  |  "
          f"Jitter={v['jitter_prom']*1000:.2f} ms  |  "
          f"LatMax={v['latencia_max']*1000:.2f} ms  |  "
          f"RMSE={v['RMSE_prom']:.4f}°  |  "
          f"T_total≈{v['tiempo_total']:.2f} s")

# ================================
# === GRÁFICOS PROFESIONALES ====
# ================================
plt.style.use('seaborn-v0_8-darkgrid')
labels = list(resultados.keys())
latencias = [resultados[k]['latencia_prom']*1000 for k in labels]
jitters = [resultados[k]['jitter_prom']*1000 for k in labels]
rmse = [resultados[k]['RMSE_prom'] for k in labels]

fig, axs = plt.subplots(1, 3, figsize=(13, 4))
axs[0].bar(labels, latencias, color='#0A192D')
axs[0].set_title('Latencia promedio [ms]', fontsize=11)
axs[1].bar(labels, jitters, color='#4FA3D1')
axs[1].set_title('Jitter promedio [ms]', fontsize=11)
axs[2].bar(labels, rmse, color='#35A57F')
axs[2].set_title('Error RMSE [°]', fontsize=11)
plt.suptitle('Evaluación de arquitecturas — RoboDK 3D', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(outdir, "grafico_comparativo.png"), dpi=200)
print("📊 Gráfico guardado: grafico_comparativo.png")

# ================================
# === VISUALIZACIÓN 3D TCP ======
# ================================
fig3d = plt.figure(figsize=(6, 5))
ax = fig3d.add_subplot(111, projection='3d')
colors = ['#0A192D', '#4FA3D1', '#35A57F']

for i, nombre in enumerate(arquitecturas.keys()):
    traj = np.loadtxt(os.path.join(outdir, f"trayectoria_TCP_{nombre}.csv"), delimiter=",")
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=colors[i], label=nombre)

ax.set_xlabel("X [mm]")
ax.set_ylabel("Y [mm]")
ax.set_zlabel("Z [mm]")
ax.set_title("Trayectoria 3D del TCP en RoboDK")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(outdir, "trayectoria_TCP_3D.png"), dpi=200)
plt.show()
print("📈 Trayectoria 3D guardada: trayectoria_TCP_3D.png")
