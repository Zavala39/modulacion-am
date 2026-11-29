# Modulación en Amplitud (AM) con Python

Actividad formativa 4 de la materia **Señales y Sistemas**  
Universidad Ciudadana de Nuevo León - Ingeniería en Desarrollo de Software  
Alumno: Mario Alberto Zavala González

## ¿Qué hace este programa?

Simula un sistema de comunicación con modulación en amplitud (AM) y analiza cómo se comporta la señal en diferentes condiciones del canal:

1. Crea una señal de información (mensaje) de 50 Hz.
2. La modula con una portadora de 1000 Hz usando AM convencional:  
   `s(t) = Ac · [1 + μ·m(t)] · cos(2π·fc·t)`
3. Grafica las señales en el dominio del tiempo y de la frecuencia (FFT).
4. Prueba cuatro escenarios:
   - **Índice de modulación** (μ = 0.5, 1.0 y 1.5): sobremodulación.
   - **Ruido** blanco gaussiano con SNR de 20, 10 y 0 dB.
   - **Atenuación** del canal (ganancia 1, 0.5 y 0.1) con ruido de fondo fijo.
   - **Distorsión no lineal**: amplificador que recorta la señal en ±1.2 y ±0.8.
5. Demodula con un detector de envolvente y mide la correlación y la SNR de salida entre el mensaje original y el recuperado.

## Requisitos

- Python 3.9 o superior
- NumPy, SciPy y Matplotlib

```bash
pip install numpy scipy matplotlib
```

## Cómo ejecutarlo

```bash
python modulacion_am.py
```

Al terminar:

- Las gráficas se guardan en la carpeta `graficas/`.
- La tabla de desempeño se imprime en la terminal y se guarda en `resultados.csv`.

## Estructura del código

| Sección | Contenido |
|---|---|
| 1. Definición de la señal de entrada | Frecuencia de muestreo, mensaje y portadora |
| 2. Implementación de la modulación | Funciones de modulación, FFT, demodulación, ruido y métricas |
| 3. Visualización de la señal modulada | Gráficas en tiempo y en frecuencia |
| 4. Análisis de ruido, atenuación y distorsión | Los cuatro escenarios de prueba |
| 5. Tabla de desempeño | Resultados en la terminal y en `resultados.csv` |

## Resultados principales

| Escenario | Condición | Correlación | SNR de salida (dB) |
|---|---|---|---|
| Índice de modulación | μ = 0.5 | 1.000 | 80.8 |
| Índice de modulación | μ = 1.5 (sobremodulación) | 0.967 | 8.4 |
| Ruido | SNR = 20 dB | 1.000 | 32.6 |
| Ruido | SNR = 0 dB | 0.949 | 5.4 |
| Atenuación | ganancia = 0.1 | 0.949 | 5.4 |
| Distorsión | recorte en ±0.8 | 0.943 | 6.4 |

## Gráficas generadas

| Archivo | Descripción |
|---|---|
| `01_mensaje.png` | Señal de información antes de modular |
| `02_portadora.png` | Portadora de 1000 Hz |
| `03_am_tiempo.png` | Señal AM con su envolvente |
| `04_espectros.png` | Espectro del mensaje y de la señal AM |
| `05_indice_modulacion.png` | Comparación de índices de modulación |
| `06_ruido.png` | Señal con ruido y mensaje recuperado |
| `07_atenuacion.png` | Señal atenuada y mensaje recuperado |
| `08_distorsion.png` | Señal recortada y su espectro con armónicas |
