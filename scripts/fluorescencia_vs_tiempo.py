"""
Fluorescencia media en función del tiempo para cada video del confocal.

Lee los .czi y calcula, para cada frame, el promedio de intensidad de toda la
imagen (proyección máxima si hay varios planos z). Cada curva se etiqueta con
el mismo nombre que su video en la carpeta fotos_y_videos.

    dF/F0 = 100 * (F - F0) / F0   [%],   F0 = percentil PERCENTIL_F0 de F en cada video

Genera, dentro de  <carpeta>/fotos_y_videos/brillo :
  - brillo.csv                       todos los datos, una fila por frame:
                                     video, frame, tiempo_s, F_medio, dF_F0_porc,
                                     experimento, loop, canal
  - brillo_todos_los_videos.png      un panel por video (para saber cuál es cuál)
  - <experimento>_loops.png          los loops de un experimento superpuestos
  - <experimento>_tiempo_real.png    el experimento entero en tiempo real
                                     (se ven los huecos entre loops)
"""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import czi_a_fotos_y_videos as conv

PERCENTIL_F0 = 10
FPS_POR_DEFECTO = 10  # solo si el .czi no guarda los tiempos de adquisición


def trazas(raiz):
    archivos = sorted(
        p
        for p in raiz.rglob("*.czi")
        if p.is_file() and not conv.CARPETAS_IGNORADAS & set(p.relative_to(raiz).parts)
    )
    out = []
    for ruta in archivos:
        try:
            info = conv.leer_czi(ruta)
        except Exception as ex:
            print(f"  [ERROR]  {ruta.relative_to(raiz)}: {ex}")
            continue
        if info is None or info["stack"].shape[1] < 2:
            continue  # vacío o foto: no es video
        stack = info["stack"]
        n_c = stack.shape[0]
        for c in range(n_c):
            datos = stack[c].astype(np.float32)  # (T, Z, Y, X)
            serie = datos[:, 0] if datos.shape[1] == 1 else datos.max(axis=1)
            F = serie.reshape(serie.shape[0], -1).mean(axis=1)
            if info["tiempos"]:
                t_abs = info["tiempos"]
                t = np.array([(x - t_abs[0]).total_seconds() for x in t_abs])
            else:
                t_abs = None
                t = np.arange(len(F)) / FPS_POR_DEFECTO
                print(
                    f"  [aviso]  {ruta.name}: sin tiempos de adquisición, uso {FPS_POR_DEFECTO} fps"
                )
            F0 = np.percentile(F, PERCENTIL_F0)
            sufijo = f"_C{c}" if n_c > 1 else ""
            nombre = conv.nombre_salida(ruta, raiz) + sufijo
            exp = (
                ruta.parent.parent
                if "AcquisitionBlock" in ruta.parent.name
                else ruta.parent
            )
            m = re.search(r"Loop(\d+)", ruta.stem)
            out.append(
                dict(
                    nombre=nombre,
                    t=t,
                    t_abs=t_abs,
                    F=F,
                    dff=100 * (F - F0) / F0,
                    exp=(conv.nombre_salida(exp, raiz) if exp != raiz else ruta.stem)
                    + sufijo,
                    loop=int(m.group(1)) if m else None,
                    canal=c,
                )
            )
            print(f"  [ok]  {nombre}  ({len(F)} frames)")
    return out


def grafico_todos(tr, carpeta):
    n = len(tr)
    cols = 2 if n > 1 else 1
    filas = int(np.ceil(n / cols))
    fig, axs = plt.subplots(filas, cols, figsize=(7 * cols, 2.4 * filas), squeeze=False)
    for ax, x in zip(axs.flat, tr):
        ax.plot(x["t"], x["dff"], lw=0.9, color="tab:green")
        ax.set_title(x["nombre"], fontsize=8)
        ax.axhline(0, color="0.7", lw=0.6)
        ax.set_xlabel("tiempo (s)", fontsize=8)
        ax.set_ylabel("dF/F0 (%)", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(carpeta / "brillo_todos_los_videos.png", dpi=130)
    plt.close(fig)


def graficos_por_experimento(tr, carpeta):
    grupos = defaultdict(list)
    for x in tr:
        if x["loop"] is not None:
            grupos[x["exp"]].append(x)
    cmap = plt.get_cmap("viridis")
    for exp, xs in grupos.items():
        xs.sort(key=lambda x: x["loop"])
        if len(xs) < 2:
            continue
        # loops superpuestos
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for i, x in enumerate(xs):
            ax.plot(
                x["t"],
                x["dff"],
                lw=1,
                color=cmap(i / max(1, len(xs) - 1)),
                label=f"Loop {x['loop']}",
            )
        ax.axhline(0, color="0.7", lw=0.6)
        ax.set_xlabel("tiempo desde el inicio del loop (s)")
        ax.set_ylabel("dF/F0 (%)")
        ax.set_title(f"{exp}: loops superpuestos")
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(carpeta / f"{exp}_loops.png", dpi=130)
        plt.close(fig)

        # experimento entero en tiempo real (F crudo, para ver tendencias y huecos)
        if all(x["t_abs"] for x in xs):
            t0 = min(x["t_abs"][0] for x in xs)
            fig, ax = plt.subplots(figsize=(12, 4))
            for i, x in enumerate(xs):
                tt = [(v - t0).total_seconds() for v in x["t_abs"]]
                ax.plot(
                    tt,
                    x["F"],
                    lw=0.9,
                    color=cmap(i / max(1, len(xs) - 1)),
                    label=f"Loop {x['loop']}",
                )
            ax.set_xlabel("tiempo desde el inicio del experimento (s)")
            ax.set_ylabel("brillo medio F (cuentas)")
            ax.set_title(f"{exp}: experimento completo en tiempo real")
            ax.legend(fontsize=8, ncol=4)
            fig.tight_layout()
            fig.savefig(carpeta / f"{exp}_tiempo_real.png", dpi=130)
            plt.close(fig)


def guardar_csv(tr, ruta):
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "video",
                "frame",
                "tiempo_s",
                "F_medio",
                "dF_F0_porc",
                "experimento",
                "loop",
                "canal",
            ]
        )
        for x in tr:
            loop = "" if x["loop"] is None else x["loop"]
            for i, (t, F, d) in enumerate(zip(x["t"], x["F"], x["dff"])):
                w.writerow(
                    [
                        x["nombre"],
                        i,
                        f"{t:.4f}",
                        f"{F:.4f}",
                        f"{d:.4f}",
                        x["exp"],
                        loop,
                        x["canal"],
                    ]
                )


def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            "Uso: python fluorescencia_vs_tiempo.py <carpeta con los .czi>"
        )
    raiz = Path(sys.argv[1]).resolve()
    if not raiz.is_dir():
        raise SystemExit(f"No existe la carpeta: {raiz}")
    carpeta = raiz / conv.CARPETA_SALIDA / "brillo"
    carpeta.mkdir(parents=True, exist_ok=True)
    print(f"Buscando videos (.czi con time-lapse) en {raiz}\n")
    tr = trazas(raiz)
    if not tr:
        print("No encontré videos.")
        return
    grafico_todos(tr, carpeta)
    graficos_por_experimento(tr, carpeta)
    guardar_csv(tr, carpeta / "brillo.csv")
    print(f"\nListo: {len(tr)} videos. Gráficos y datos en: {carpeta}")


if __name__ == "__main__":
    main()
