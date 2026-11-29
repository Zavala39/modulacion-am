"""
Actividad formativa 4 - Señales y Sistemas
Implementación y análisis de un sistema de modulación en amplitud (AM)

Alumno: Mario Alberto Zavala González
Universidad Ciudadana de Nuevo León - Ingeniería en Desarrollo de Software

Este programa:
  1. Crea una señal de información (mensaje) de baja frecuencia.
  2. La modula en amplitud con una portadora de alta frecuencia.
  3. Grafica las señales en el dominio del tiempo y de la frecuencia (FFT).
  4. Prueba el sistema en distintos escenarios: índice de modulación,
     ruido, atenuación del canal y distorsión no lineal (recorte).
  5. Demodula la señal con un detector de envolvente y mide qué tan
     parecido queda el mensaje recuperado al original.

Requisitos: numpy, scipy, matplotlib
Uso:        python modulacion_am.py
Las gráficas se guardan en la carpeta "graficas" y la tabla de
resultados en "resultados.csv".
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert, butter, filtfilt

# Carpeta donde se guardan las gráficas
CARPETA = "graficas"
os.makedirs(CARPETA, exist_ok=True)

# Semilla fija para que el ruido salga igual cada vez que se corre
rng = np.random.default_rng(42)


# =====================================================================
# 1. DEFINICIÓN DE LA SEÑAL DE ENTRADA
# =====================================================================
fs = 50_000          # frecuencia de muestreo (Hz)
T = 1.0              # duración de la señal (s), 1 s da resolución de 1 Hz en la FFT
t = np.arange(0, T, 1 / fs)

fm = 50              # frecuencia del mensaje (Hz) -> señal de baja frecuencia
Am = 1.0             # amplitud del mensaje
mensaje = Am * np.cos(2 * np.pi * fm * t)

fc = 1000            # frecuencia de la portadora (Hz) -> alta frecuencia
Ac = 1.0             # amplitud de la portadora
portadora = Ac * np.cos(2 * np.pi * fc * t)

mu = 0.5             # índice de modulación (0 < mu <= 1 para no sobremodular)

# Ventana de tiempo que se muestra en las gráficas (2 periodos del mensaje).
# Se toma de la mitad de la señal para no mostrar el efecto de borde del filtro.
T0 = 0.5
VENTANA = 0.04
idx = (t >= T0) & (t < T0 + VENTANA)
tt = (t[idx] - T0) * 1000     # eje de tiempo en ms para las gráficas


# =====================================================================
# 2. IMPLEMENTACIÓN DE LA MODULACIÓN
# =====================================================================
def modular_am(m, mu, Ac=Ac):
    """AM convencional: s(t) = Ac * [1 + mu*m(t)] * cos(2*pi*fc*t).
    Es decir, la portadora se multiplica por el mensaje (más una componente
    de directa para que la envolvente nunca sea negativa)."""
    return Ac * (1 + mu * m) * np.cos(2 * np.pi * fc * t)


def espectro(x):
    """Regresa frecuencias y magnitud de la FFT de un solo lado."""
    N = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(N, 1 / fs)
    mag = 2 * np.abs(X) / N
    return f, mag


def demodular_envolvente(s, mu):
    """Detector de envolvente: magnitud de la señal analítica (Hilbert)
    + filtro pasa bajas. Después se quita la componente de directa para
    recuperar el mensaje. Se normaliza con el promedio de la envolvente,
    así el receptor no necesita saber cuánto se atenuó la señal."""
    envolvente = np.abs(hilbert(s))
    b, a = butter(4, 200 / (fs / 2), btype="low")   # pasa bajas de 200 Hz
    envolvente = filtfilt(b, a, envolvente)
    nivel_dc = np.mean(envolvente)
    return (envolvente / nivel_dc - 1) / mu


def agregar_ruido(s, snr_db):
    """Agrega ruido blanco gaussiano para obtener la SNR indicada (dB)."""
    potencia_senal = np.mean(s ** 2)
    potencia_ruido = potencia_senal / (10 ** (snr_db / 10))
    ruido = rng.normal(0, np.sqrt(potencia_ruido), len(s))
    return s + ruido


def metricas(original, recuperado):
    """Correlación y SNR de salida entre el mensaje original y el recuperado.
    Se ignoran los extremos para evitar el efecto de borde del filtro."""
    o = original[2000:-2000]
    r = recuperado[2000:-2000]
    correlacion = np.corrcoef(o, r)[0, 1]
    error = o - r
    snr_salida = 10 * np.log10(np.var(o) / np.var(error))
    return correlacion, snr_salida


senal_am = modular_am(mensaje, mu)
resultados = []   # aquí se va guardando la tabla de desempeño


# =====================================================================
# 3. VISUALIZACIÓN DE LA SEÑAL MODULADA
# =====================================================================

# --- Señal de entrada (mensaje) antes de modular ---
plt.figure(figsize=(9, 3.2))
plt.plot(tt, mensaje[idx], color="tab:blue")
plt.title(f"Señal de información (mensaje), fm = {fm} Hz")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Amplitud")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{CARPETA}/01_mensaje.png", dpi=150)

# --- Portadora ---
plt.figure(figsize=(9, 3.2))
plt.plot(tt, portadora[idx], color="tab:orange", lw=0.8)
plt.title(f"Señal portadora, fc = {fc} Hz")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Amplitud")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{CARPETA}/02_portadora.png", dpi=150)

# --- Señal AM en el tiempo con su envolvente ---
plt.figure(figsize=(9, 3.6))
plt.plot(tt, senal_am[idx], color="tab:green", lw=0.8, label="Señal AM")
plt.plot(tt, Ac * (1 + mu * mensaje[idx]), "k--", lw=1.2, label="Envolvente")
plt.plot(tt, -Ac * (1 + mu * mensaje[idx]), "k--", lw=1.2)
plt.title(f"Señal modulada en amplitud (μ = {mu})")
plt.xlabel("Tiempo (ms)")
plt.ylabel("Amplitud")
plt.legend(loc="upper right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{CARPETA}/03_am_tiempo.png", dpi=150)

# --- Espectros: mensaje y señal AM ---
f, mag_m = espectro(mensaje)
_, mag_am = espectro(senal_am)
fig, ax = plt.subplots(2, 1, figsize=(9, 5.5))
ax[0].plot(f[f <= 200], mag_m[f <= 200], color="tab:blue")
ax[0].set_title("Espectro del mensaje")
ax[0].set_xlabel("Frecuencia (Hz)")
ax[0].set_ylabel("Magnitud")
ax[0].set_ylim(0, 1.2)
ax[0].grid(alpha=0.3)
rango = (f >= 850) & (f <= 1150)
ax[1].plot(f[rango], mag_am[rango], color="tab:green")
ax[1].set_title("Espectro de la señal AM: portadora en fc y bandas laterales en fc ± fm")
ax[1].set_xlabel("Frecuencia (Hz)")
ax[1].set_ylabel("Magnitud")
ax[1].set_ylim(0, 1.2)
ax[1].grid(alpha=0.3)
for x, txt in [(fc - fm, "fc - fm"), (fc, "fc"), (fc + fm, "fc + fm")]:
    ax[1].annotate(txt, (x, mag_am[int(x)]), textcoords="offset points",
                   xytext=(0, 6), ha="center", fontsize=9)
plt.tight_layout()
plt.savefig(f"{CARPETA}/04_espectros.png", dpi=150)


# =====================================================================
# 4. ANÁLISIS DE RUIDO, ATENUACIÓN Y DISTORSIÓN
# =====================================================================

# --- Escenario A: índice de modulación (sobremodulación = distorsión) ---
fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
for i, mu_i in enumerate([0.5, 1.0, 1.5]):
    s = modular_am(mensaje, mu_i)
    rec = demodular_envolvente(s, mu_i)
    corr, snr_out = metricas(mensaje, rec)
    resultados.append(("Índice de modulación", f"μ = {mu_i}", "-", corr, snr_out))
    ax[i].plot(tt, s[idx], color="tab:green", lw=0.7)
    ax[i].plot(tt, Ac * np.abs(1 + mu_i * mensaje[idx]), "k--", lw=1)
    ax[i].set_title(f"μ = {mu_i}" + ("  (sobremodulación)" if mu_i > 1 else ""))
    ax[i].set_ylabel("Amplitud")
    ax[i].grid(alpha=0.3)
ax[2].set_xlabel("Tiempo (ms)")
plt.tight_layout()
plt.savefig(f"{CARPETA}/05_indice_modulacion.png", dpi=150)

# --- Escenario B: ruido blanco con distintas SNR ---
fig, ax = plt.subplots(3, 2, figsize=(11, 7), sharex=True)
for i, snr in enumerate([20, 10, 0]):
    s_ruido = agregar_ruido(senal_am, snr)
    rec = demodular_envolvente(s_ruido, mu)
    corr, snr_out = metricas(mensaje, rec)
    resultados.append(("Ruido AWGN", f"SNR = {snr} dB", snr, corr, snr_out))
    ax[i, 0].plot(tt, s_ruido[idx], color="tab:red", lw=0.6)
    ax[i, 0].set_title(f"Señal AM con ruido, SNR = {snr} dB")
    ax[i, 0].set_ylabel("Amplitud")
    ax[i, 0].grid(alpha=0.3)
    ax[i, 1].plot(tt, mensaje[idx], "k--", lw=1, label="Original")
    ax[i, 1].plot(tt, rec[idx], color="tab:blue", lw=1.2, label="Recuperado")
    ax[i, 1].set_title(f"Mensaje recuperado (correlación = {corr:.3f})")
    ax[i, 1].grid(alpha=0.3)
ax[0, 1].legend(loc="upper right", fontsize=8)
ax[2, 0].set_xlabel("Tiempo (ms)")
ax[2, 1].set_xlabel("Tiempo (ms)")
plt.tight_layout()
plt.savefig(f"{CARPETA}/06_ruido.png", dpi=150)

# --- Escenario C: atenuación del canal con el mismo ruido de fondo ---
# El ruido del canal se queda fijo (el de SNR = 20 dB sin atenuar) y la señal
# llega cada vez más débil, como si el receptor estuviera más lejos.
potencia_ruido = np.mean(senal_am ** 2) / (10 ** (20 / 10))
ruido_fijo = rng.normal(0, np.sqrt(potencia_ruido), len(t))
fig, ax = plt.subplots(3, 2, figsize=(11, 7), sharex=True)
for i, g in enumerate([1.0, 0.5, 0.1]):
    s_canal = g * senal_am + ruido_fijo
    snr_efectiva = 10 * np.log10(np.mean((g * senal_am) ** 2) / potencia_ruido)
    rec = demodular_envolvente(s_canal, mu)
    corr, snr_out = metricas(mensaje, rec)
    resultados.append(("Atenuación", f"ganancia = {g}", round(snr_efectiva, 1), corr, snr_out))
    ax[i, 0].plot(tt, s_canal[idx], color="tab:purple", lw=0.6)
    ax[i, 0].set_ylim(-1.8, 1.8)
    ax[i, 0].set_title(f"Señal recibida, ganancia {g} (SNR ≈ {snr_efectiva:.0f} dB)")
    ax[i, 0].set_ylabel("Amplitud")
    ax[i, 0].grid(alpha=0.3)
    ax[i, 1].plot(tt, mensaje[idx], "k--", lw=1, label="Original")
    ax[i, 1].plot(tt, rec[idx], color="tab:blue", lw=1.2, label="Recuperado")
    ax[i, 1].set_title(f"Mensaje recuperado (correlación = {corr:.3f})")
    ax[i, 1].grid(alpha=0.3)
ax[0, 1].legend(loc="upper right", fontsize=8)
ax[2, 0].set_xlabel("Tiempo (ms)")
ax[2, 1].set_xlabel("Tiempo (ms)")
plt.tight_layout()
plt.savefig(f"{CARPETA}/07_atenuacion.png", dpi=150)

# --- Escenario D: distorsión no lineal (amplificador que se satura) ---
# La señal AM tiene picos de 1.5; si el amplificador solo aguanta 1.2 o 0.8
# se recortan los picos y aparecen armónicas.
fig, ax = plt.subplots(3, 2, figsize=(11, 7))
for i, limite in enumerate([None, 1.2, 0.8]):
    s_dist = senal_am if limite is None else np.clip(senal_am, -limite, limite)
    rec = demodular_envolvente(s_dist, mu)
    corr, snr_out = metricas(mensaje, rec)
    nombre = "sin recorte" if limite is None else f"recorte en ±{limite}"
    resultados.append(("Distorsión (recorte)", nombre, "-", corr, snr_out))
    ax[i, 0].plot(tt, s_dist[idx], color="tab:brown", lw=0.7)
    ax[i, 0].set_ylim(-1.7, 1.7)
    ax[i, 0].set_title(f"Señal AM {nombre}")
    ax[i, 0].set_ylabel("Amplitud")
    ax[i, 0].grid(alpha=0.3)
    f, mag = espectro(s_dist)
    rango = f <= 6000
    ax[i, 1].plot(f[rango], 20 * np.log10(mag[rango] + 1e-6), color="tab:brown", lw=0.8)
    ax[i, 1].set_ylim(-80, 5)
    ax[i, 1].set_title(f"Espectro (dB) - correlación = {corr:.3f}")
    ax[i, 1].set_ylabel("dB")
    ax[i, 1].grid(alpha=0.3)
ax[2, 0].set_xlabel("Tiempo (ms)")
ax[2, 1].set_xlabel("Frecuencia (Hz)")
plt.tight_layout()
plt.savefig(f"{CARPETA}/08_distorsion.png", dpi=150)


# =====================================================================
# 5. TABLA DE DESEMPEÑO
# =====================================================================
print("\nDesempeño del sistema AM en distintos escenarios")
print("-" * 78)
print(f"{'Escenario':<22}{'Condición':<20}{'SNR entrada':>12}{'Correlación':>13}{'SNR salida':>12}")
print("-" * 78)
with open("resultados.csv", "w", encoding="utf-8") as archivo:
    archivo.write("escenario,condicion,snr_entrada_db,correlacion,snr_salida_db\n")
    for esc, cond, snr_in, corr, snr_out in resultados:
        print(f"{esc:<22}{cond:<20}{str(snr_in):>12}{corr:>13.3f}{snr_out:>12.1f}")
        archivo.write(f"{esc},{cond},{snr_in},{corr:.4f},{snr_out:.2f}\n")
print("-" * 78)
print(f"Gráficas guardadas en la carpeta '{CARPETA}'")

plt.show()
