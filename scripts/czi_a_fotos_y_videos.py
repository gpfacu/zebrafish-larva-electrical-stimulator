"""
Convierte todos los .czi del confocal Zeiss a fotos (.png) y videos (.avi),
en color (con el color de cada canal guardado en el .czi).

  - .czi con una sola imagen  -> FOTO  (.png)
  - .czi con time-lapse       -> VIDEO (.avi, a la velocidad real de adquisicion)
  - .czi con z-stack          -> FOTO de la proyeccion maxima (.png)
  - experimentos en varios loops (.czmbi) -> ademas un video "_completo"
    con todos los loops pegados en orden
  - .czi vacios (adquisicion cortada) -> se saltean

Los resultados quedan en  <carpeta>\\fotos_y_videos
"""

import re
import struct
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

try:
    import zstandard
except ImportError:
    zstandard = None

CARPETA_SALIDA = "fotos_y_videos"
CARPETAS_IGNORADAS = {CARPETA_SALIDA}
FORMATO_FOTO = ".png"
COLOR_POR_DEFECTO = (0, 255, 0)  # verde

# tipos de pixel de CZI -> (dtype de numpy, canales por pixel)

TIPOS_PIXEL = {
    0: (np.uint8, 1),  # Gray8
    1: (np.uint16, 1),  # Gray16
    2: (np.float32, 1),  # Gray32Float
    3: (np.uint8, 3),  # Bgr24
    4: (np.uint16, 3),  # Bgr48
}


# ----------------------------------------------------------------------------
# Lectura del formato CZI
# ----------------------------------------------------------------------------


def _leer_segmento(datos, pos):
    """Devuelve (id, inicio de los datos) del segmento que empieza en pos."""
    sid = datos[pos : pos + 16].rstrip(b"\0").decode("ascii", "replace")
    return sid, pos + 32


def _entrada_directorio(datos, q):
    """Lee una entrada de directorio (DirectoryEntryDV). Devuelve (dict, nueva_pos)."""
    tipo_pixel, pos_archivo, _, compresion, piramide = struct.unpack(
        "<iqiiB", datos[q + 2 : q + 23]
    )
    n_dims = struct.unpack("<i", datos[q + 28 : q + 32])[0]
    dims = {}
    r = q + 32
    for _ in range(n_dims):
        nombre = datos[r : r + 4].rstrip(b"\0").decode("ascii", "replace")
        inicio, tam, _, tam_guardado = struct.unpack("<iifi", datos[r + 4 : r + 20])
        dims[nombre] = (inicio, tam, tam_guardado)
        r += 20
    return (
        dict(
            tipo_pixel=tipo_pixel,
            pos=pos_archivo,
            compresion=compresion,
            piramide=piramide,
            dims=dims,
            n_dims=n_dims,
        ),
        r,
    )


def _descomprimir(crudo, compresion, n_bytes):
    if compresion == 0:
        return crudo
    if compresion in (5, 6):
        if zstandard is None:
            raise RuntimeError(
                "Falta el paquete 'zstandard': corre  pip install zstandard"
            )
        hilo = False
        if compresion == 6:
            # zstd1: cabecera propia de Zeiss antes del stream zstd
            tam_cab = crudo[0]
            i = 1
            while i < tam_cab:
                if crudo[i] == 1:  # chunk "hiLoByteUnpack"
                    hilo = bool(crudo[i + 1] & 1)
                    i += 2
                else:
                    break
            crudo = crudo[tam_cab:]
        plano = zstandard.ZstdDecompressor().decompress(crudo, max_output_size=n_bytes)
        if hilo:
            a = np.frombuffer(plano, np.uint8)
            mitad = a.size // 2
            plano = (
                a[:mitad].astype(np.uint16) | (a[mitad:].astype(np.uint16) << 8)
            ).tobytes()
        return plano
    raise RuntimeError(f"Compresion CZI tipo {compresion} no soportada por este script")


class CZI:
    def __init__(self, ruta):
        self.ruta = Path(ruta)
        self.datos = self.ruta.read_bytes()
        sid, p = _leer_segmento(self.datos, 0)
        if sid != "ZISRAWFILE":
            raise ValueError("no es un archivo CZI")
        pos_dir, pos_meta = struct.unpack("<qq", self.datos[p + 52 : p + 68])
        self.subbloques = self._leer_directorio(pos_dir)
        self.xml = self._leer_metadata(pos_meta)

    def _leer_directorio(self, pos):
        if pos <= 0:
            return []
        sid, p = _leer_segmento(self.datos, pos)
        if sid != "ZISRAWDIRECTORY":
            return []
        n = struct.unpack("<i", self.datos[p : p + 4])[0]
        q = p + 128
        entradas = []
        for _ in range(n):
            e, q = _entrada_directorio(self.datos, q)
            entradas.append(e)
        return entradas

    def _leer_metadata(self, pos):
        if pos <= 0:
            return ""
        sid, p = _leer_segmento(self.datos, pos)
        tam = struct.unpack("<i", self.datos[p : p + 4])[0]
        return self.datos[p + 256 : p + 256 + tam].decode("utf-8", "replace")

    def leer_subbloque(self, e):
        """Devuelve (imagen numpy, xml de metadata del subbloque)."""
        _, p = _leer_segmento(self.datos, e["pos"])
        tam_meta, tam_adj, tam_datos = struct.unpack("<iiq", self.datos[p : p + 16])
        cab = max(256, 16 + 32 + 20 * e["n_dims"])
        meta = self.datos[p + cab : p + cab + tam_meta].decode("utf-8", "replace")
        crudo = self.datos[p + cab + tam_meta : p + cab + tam_meta + tam_datos]
        dtype, canales = TIPOS_PIXEL[e["tipo_pixel"]]
        ancho = e["dims"]["X"][2]
        alto = e["dims"]["Y"][2]
        n_bytes = ancho * alto * canales * np.dtype(dtype).itemsize
        if e["compresion"] == 1:  # JPEG
            img = cv2.imdecode(np.frombuffer(crudo, np.uint8), cv2.IMREAD_UNCHANGED)
        else:
            plano = _descomprimir(crudo, e["compresion"], n_bytes)
            img = np.frombuffer(plano, dtype)[: ancho * alto * canales]
            img = img.reshape((alto, ancho, canales) if canales > 1 else (alto, ancho))
        return img, meta

    def tam_pixel_um(self):
        """Tamaño de pixel en micrones (x), o None."""
        try:
            raiz = ET.fromstring(self.xml)
            for d in raiz.iter("Distance"):
                if d.get("Id") == "X":
                    return float(d.find("Value").text) * 1e6
        except Exception:
            pass
        return None

    def colores(self):
        """Dict {indice de canal: (R, G, B)} segun el color guardado en el .czi."""
        out = {}
        try:
            raiz = ET.fromstring(self.xml)
        except Exception:
            return out
        for ch in raiz.iter("Channel"):
            cid = ch.get("Id", "")
            m = re.fullmatch(r"Channel:(\d+)", cid)
            if not m or int(m.group(1)) in out:
                continue
            col = ch.find("Color")
            if col is None or not col.text:
                continue
            h = col.text.strip().lstrip("#")
            if len(h) == 8:  # formato #AARRGGBB
                h = h[2:]
            if len(h) == 6:
                rgb = tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))
                if rgb != (0, 0, 0):
                    out[int(m.group(1))] = rgb
        return out


def _tiempo(meta):
    m = re.search(r"<AcquisitionTime>([^<]+)</AcquisitionTime>", meta)
    if not m:
        return None
    t = m.group(1).rstrip("Z")
    if "." in t:
        base, frac = t.split(".")
        t = f"{base}.{frac[:6]}"
    try:
        return datetime.fromisoformat(t)
    except ValueError:
        return None


def leer_czi(ruta):
    """
    Devuelve un dict con:
      stack: array (C, T, Z, Y, X) o (C, T, Z, Y, X, 3) para color
      tiempos: lista de datetimes por T (o None)
      tam_pixel_um
    o None si el archivo no tiene imagenes.
    """
    czi = CZI(ruta)
    subs = [
        e
        for e in czi.subbloques
        if e["piramide"] == 0 and e["dims"]["X"][1] == e["dims"]["X"][2]
    ]
    if not subs:
        return None

    def idx(e, d):
        return e["dims"][d][0] if d in e["dims"] else 0

    ts = sorted({idx(e, "T") for e in subs})
    zs = sorted({idx(e, "Z") for e in subs})
    cs = sorted({idx(e, "C") for e in subs})

    # lienzo que abarca todos los tiles (por si hay mosaicos)
    x0 = min(e["dims"]["X"][0] for e in subs)
    y0 = min(e["dims"]["Y"][0] for e in subs)
    x1 = max(e["dims"]["X"][0] + e["dims"]["X"][1] for e in subs)
    y1 = max(e["dims"]["Y"][0] + e["dims"]["Y"][1] for e in subs)
    dtype, canales = TIPOS_PIXEL[subs[0]["tipo_pixel"]]
    forma = (len(cs), len(ts), len(zs), y1 - y0, x1 - x0) + (
        (3,) if canales == 3 else ()
    )
    stack = np.zeros(forma, dtype)

    tiempos = {}
    for e in subs:
        img, meta = czi.leer_subbloque(e)
        c, t, z = cs.index(idx(e, "C")), ts.index(idx(e, "T")), zs.index(idx(e, "Z"))
        x, y = e["dims"]["X"][0] - x0, e["dims"]["Y"][0] - y0
        stack[c, t, z, y : y + img.shape[0], x : x + img.shape[1]] = img
        tt = _tiempo(meta)
        if tt is not None and t not in tiempos:
            tiempos[t] = tt

    lista_t = [tiempos.get(i) for i in range(len(ts))]
    if any(v is None for v in lista_t):
        lista_t = None
    tabla = czi.colores()
    colores = [tabla.get(c, COLOR_POR_DEFECTO) for c in cs]
    return dict(
        stack=stack, tiempos=lista_t, tam_pixel_um=czi.tam_pixel_um(), colores=colores
    )


# ----------------------------------------------------------------------------
# Guardado
# ----------------------------------------------------------------------------


def a_8bits(arr):
    """Escala a 8 bits con contraste fijo (percentiles 0.1-99.9 de todo el stack)."""
    lo, hi = np.percentile(arr, (0.1, 99.9))
    if hi <= lo:
        hi = lo + 1
    return np.clip((arr.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(
        np.uint8
    )


def colorear(img8, rgb):
    """Pasa una imagen (o stack) de 8 bits en gris a color BGR con el color del canal."""
    if img8.ndim >= 3 and img8.shape[-1] == 3:  # ya es color
        return img8
    r, g, b = rgb
    factor = np.array([b, g, r], np.float32) / 255.0
    return (img8[..., None].astype(np.float32) * factor).astype(np.uint8)


def guardar_foto(ruta, img_bgr):
    # cv2.imwrite falla con rutas con tildes/ñ en Windows; imencode + tofile no
    params = (
        [cv2.IMWRITE_JPEG_QUALITY, 95]
        if ruta.suffix.lower() in (".jpg", ".jpeg")
        else []
    )
    ok, buf = cv2.imencode(ruta.suffix, img_bgr, params)
    if not ok:
        raise RuntimeError(f"no se pudo codificar {ruta.name}")
    buf.tofile(str(ruta))


def guardar_avi(ruta, frames_bgr, fps):
    alto, ancho = frames_bgr.shape[1:3]
    vw = cv2.VideoWriter(
        str(ruta), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (ancho, alto), True
    )
    if not vw.isOpened():
        raise RuntimeError(f"no se pudo crear el video {ruta.name}")
    for f in frames_bgr:
        vw.write(f)
    vw.release()


def fps_de(tiempos, por_defecto=10.0):
    if not tiempos or len(tiempos) < 2:
        return por_defecto
    dts = np.diff([(t - tiempos[0]).total_seconds() for t in tiempos])
    dt = float(np.median(dts))
    return 1.0 / dt if dt > 0 else por_defecto


def nombre_salida(ruta_czi, raiz):
    """<carpeta de primer nivel>__<nombre del archivo>, o solo el nombre si esta en la raiz."""
    rel = ruta_czi.relative_to(raiz)
    if len(rel.parts) > 1:
        return f"{rel.parts[0]}__{ruta_czi.stem}"
    return ruta_czi.stem


def convertir(ruta_czi, salida, nombre):
    info = leer_czi(ruta_czi)
    if info is None:
        print(
            f"  [vacio]  {nombre}: no tiene imagenes (adquisicion cortada?), se saltea"
        )
        return None
    stack = info["stack"]
    n_c, n_t, n_z = stack.shape[:3]
    resultado = None
    for c in range(n_c):
        suf = f"_C{c}" if n_c > 1 else ""
        datos = stack[c]
        rgb = info["colores"][c]
        if n_t > 1:
            serie = datos[:, 0] if n_z == 1 else datos.max(axis=1)
            fps = fps_de(info["tiempos"])
            guardar_avi(
                salida / f"{nombre}{suf}.avi", colorear(a_8bits(serie), rgb), fps
            )
            print(f"  [video]  {nombre}{suf}.avi  ({n_t} frames, {fps:.2f} fps)")
            resultado = dict(serie=serie, tiempos=info["tiempos"], rgb=rgb)
        else:
            img = datos[0, 0] if n_z == 1 else datos[0].max(axis=0)
            guardar_foto(
                salida / f"{nombre}{suf}{FORMATO_FOTO}", colorear(a_8bits(img), rgb)
            )
            tipo = "foto" if n_z == 1 else f"z-stack de {n_z} planos, proyeccion maxima"
            print(
                f"  [foto]   {nombre}{suf}{FORMATO_FOTO}  ({img.shape[1]}x{img.shape[0]}, {tipo})"
            )
    return resultado


def video_completo(czmbi, videos, salida, nombre):
    """Pega en orden todos los loops de time-lapse descriptos en el .czmbi."""
    try:
        docs = [
            d.text.replace("\\", "/")
            for d in ET.parse(czmbi).getroot().iter("Document")
        ]
    except Exception:
        return
    partes = [videos[Path(d).name] for d in docs if Path(d).name in videos]
    if len(partes) < 2 or len({p["serie"].shape[1:] for p in partes}) != 1:
        return
    serie = np.concatenate([p["serie"] for p in partes])
    fps = fps_de(partes[0]["tiempos"])
    guardar_avi(
        salida / f"{nombre}_completo.avi",
        colorear(a_8bits(serie), partes[0]["rgb"]),
        fps,
    )
    print(
        f"  [video]  {nombre}_completo.avi  ({len(partes)} loops pegados, {serie.shape[0]} frames)"
    )


def main():
    raiz = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    salida = raiz / CARPETA_SALIDA
    archivos = sorted(
        p
        for p in raiz.rglob("*.czi")
        if p.is_file() and not CARPETAS_IGNORADAS & set(p.relative_to(raiz).parts)
    )
    if not archivos:
        print(f"No encontre archivos .czi en {raiz}")
        return
    salida.mkdir(exist_ok=True)
    print(f"Encontre {len(archivos)} archivos .czi en {raiz}\n")

    videos = defaultdict(
        dict
    )  # carpeta del experimento -> {nombre del .czi: resultado}
    usados = set()
    n_ok = errores = 0
    for ruta in archivos:
        nombre = nombre_salida(ruta, raiz)
        base, k = nombre, 2
        while nombre.lower() in usados:  # por si dos archivos dan el mismo nombre
            nombre = f"{base}_{k}"
            k += 1
        usados.add(nombre.lower())
        try:
            r = convertir(ruta, salida, nombre)
        except Exception as ex:
            errores += 1
            print(f"  [ERROR]  {ruta.relative_to(raiz)}: {ex}")
            continue
        if r is not None:
            n_ok += 1
            exp = (
                ruta.parent.parent
                if "AcquisitionBlock" in ruta.parent.name
                else ruta.parent
            )
            videos[exp][ruta.name] = r

    for czmbi in sorted(raiz.rglob("*.czmbi")):
        if (
            CARPETAS_IGNORADAS & set(czmbi.relative_to(raiz).parts)
            or czmbi.parent not in videos
        ):
            continue
        try:
            video_completo(
                czmbi, videos[czmbi.parent], salida, nombre_salida(czmbi, raiz)
            )
        except Exception as ex:
            print(f"  [ERROR]  {czmbi.name}: {ex}")

    print(
        f"\nListo. Todo quedo en: {salida}"
        + (f"  ({errores} archivos con error)" if errores else "")
    )


if __name__ == "__main__":
    main()
