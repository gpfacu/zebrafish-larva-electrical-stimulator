"""
Procesa todos los videos de una carpeta: calcula el brillo medio de una región
(ROI) en cada frame, detecta los frames en los que el brillo sube y guarda un CSV y un gráfico por video.

Salida, en <carpeta de salida>:
  - <video>_brillo.csv      una fila por frame: frame, brillo
  - <video>_brillo.png      brillo vs frame, con el umbral y los eventos detectados
  - resumen_eventos.csv     una fila por evento de todos los videos

El CSV de cada video es el que lee el notebook de análisis para ubicar los
estímulos, así que los videos se tienen que llamar  pezN-arrayM-....
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- PARÁMETROS (modificar aquí) ----------------
EXTENSIONES = {".avi", ".mp4", ".mov", ".mkv"}

# ROI donde aparece el LED, como fracción del frame: x de izquierda a derecha, y de arriba hacia abajo.
ROI_X = (0.0, 0.2)
ROI_Y = (0.8, 1.0)

# Umbral de detección: línea base (mediana) + máx(N_SIGMAS·σ, SALTO_MINIMO),
# con σ = 1.4826·MAD. SALTO_MINIMO evita que el ruido cuente como evento cuando
# el fondo es muy estable (σ chica).
N_SIGMAS = 5
SALTO_MINIMO = 10  # niveles de gris (0–255)

# Eventos que empiezan a menos de T_SEP_EVENTOS del anterior se descartan (mismo criterio que T_SEP_PULSOS en el notebook)
T_SEP_EVENTOS = 1.0  # s

SALTEAR_YA_PROCESADOS = False  # True = saltea videos que ya tienen CSV y PNG
MARCAR_EVENTOS = True  # True = bandas rojas sobre los eventos en el gráfico
# -------------------------------------------------------------


def extraer_brillo(ruta, roi_x=ROI_X, roi_y=ROI_Y):
    """Brillo medio (escala de grises) de la ROI en cada frame."""
    cap = cv2.VideoCapture(str(ruta))
    if not cap.isOpened():
        raise IOError(f"No se pudo abrir {ruta}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    x0, x1 = int(ancho * roi_x[0]), int(ancho * roi_x[1])
    y0, y1 = int(alto * roi_y[0]), int(alto * roi_y[1])

    brillo = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brillo.append(gris[y0:y1, x0:x1].mean())
    cap.release()
    return np.array(brillo), fps


def detectar_eventos(brillo, fps, n_sigmas=N_SIGMAS):
    """Agrupa frames consecutivos sobre el umbral -> lista de (inicio, fin)."""
    base = np.median(brillo)
    sigma = np.median(np.abs(brillo - base)) * 1.4826
    umbral = base + max(n_sigmas * sigma, SALTO_MINIMO)
    idx = np.flatnonzero(brillo > umbral)
    if len(idx) == 0:
        return [], umbral
    grupos = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    eventos = []
    for g in grupos:
        if eventos and g[0] - eventos[-1][0] < T_SEP_EVENTOS * fps:
            continue  # mismo pulso que el anterior: se ignora
        eventos.append((int(g[0]), int(g[-1])))
    return eventos, umbral


def guardar_csv(ruta, brillo):
    np.savetxt(
        ruta,
        np.column_stack([np.arange(len(brillo)), brillo]),
        delimiter=",",
        header="frame,brillo",
        comments="",
        fmt=["%d", "%.4f"],
    )


def guardar_grafico(ruta, nombre, brillo, eventos, umbral):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(brillo, lw=0.8, color="tab:blue", label="Brillo medio de la ROI")
    ax.axhline(umbral, color="gray", ls="--", lw=0.8, label="Umbral")
    if MARCAR_EVENTOS:
        for a, b in eventos:
            ax.axvspan(
                a - 20, b + 20, color="tab:red", alpha=0.3
            )  # ±20 frames para que se vea
    ax.set_xlabel("Frame")
    ax.set_ylabel("Brillo medio (0–255)")
    ax.set_title(f"{nombre}: brillo de la ROI vs. frame ({len(eventos)} eventos)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)  # libera memoria entre videos


def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            "Uso: python detectar_estimulo.py <carpeta de videos> [carpeta de salida]"
        )
    carpeta_videos = Path(sys.argv[1]).resolve()
    if not carpeta_videos.is_dir():
        raise SystemExit(f"No existe la carpeta de videos: {carpeta_videos}")
    salida = (
        Path(sys.argv[2]).resolve()
        if len(sys.argv) > 2
        else carpeta_videos.parent / "brillo_por_frame"
    )
    salida.mkdir(parents=True, exist_ok=True)

    videos = sorted(
        p
        for p in carpeta_videos.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONES
    )
    if not videos:
        raise SystemExit(f"No se encontraron videos en {carpeta_videos}")

    print(f"{len(videos)} videos encontrados en {carpeta_videos}\n")
    resumen = []  # una fila por evento detectado, de todos los videos

    for i, video in enumerate(videos, 1):
        nombre = video.stem
        csv_path = salida / f"{nombre}_brillo.csv"
        png_path = salida / f"{nombre}_brillo.png"

        if SALTEAR_YA_PROCESADOS and csv_path.exists() and png_path.exists():
            print(f"[{i}/{len(videos)}] {video.name}: ya procesado, se saltea")
            continue

        print(f"[{i}/{len(videos)}] {video.name} ...", end=" ", flush=True)
        try:
            brillo, fps = extraer_brillo(video)
            if len(brillo) == 0:
                raise ValueError("el video no tiene frames legibles")
            if not fps or fps <= 0:
                raise ValueError("el video no informa sus fps")
            eventos, umbral = detectar_eventos(brillo, fps)

            guardar_csv(csv_path, brillo)
            guardar_grafico(png_path, nombre, brillo, eventos, umbral)

            for n, (a, b) in enumerate(eventos, 1):
                resumen.append(
                    [
                        video.name,
                        n,
                        a,
                        b,
                        round(a / fps, 3),
                        round(b / fps, 3),
                        round(float(brillo[a : b + 1].max()), 2),
                    ]
                )
            print(f"{len(brillo)} frames, {len(eventos)} eventos")
        except Exception as e:  # un video fallido no frena el lote
            print(f"ERROR: {e}")
            resumen.append([video.name, "ERROR", str(e), "", "", "", ""])

    # Resumen de eventos de todos los videos
    if resumen:
        ruta_res = salida / "resumen_eventos.csv"
        modo = "a" if SALTEAR_YA_PROCESADOS else "w"
        nuevo = modo == "w" or not ruta_res.exists()
        with open(ruta_res, modo, newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if nuevo:
                w.writerow(
                    [
                        "video",
                        "evento",
                        "frame_inicio",
                        "frame_fin",
                        "t_inicio_s",
                        "t_fin_s",
                        "pico_brillo",
                    ]
                )
            w.writerows(resumen)
        print(f"\nResumen de eventos: {ruta_res}")
    print("Listo.")


if __name__ == "__main__":
    main()
