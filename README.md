# Análisis de respuesta a estímulos eléctricos en larvas de pez cebra

Código para analizar experimentos de estimulación eléctrica en larvas de pez cebra, por dos vías:

- **Comportamiento.** Videos de la cola (100 Hz) analizados con DeepLabCut. Se calcula la velocidad de un punto de la cola, se detectan los estímulos a partir de un LED que aparece en el video y se estima la **probabilidad de respuesta en función de la corriente** del estímulo.
- **Fluorescencia.** Videos del microscopio confocal (`.czi`, Zeiss) de larvas NeuroD. Se calcula la fluorescencia media de cada frame y su variación relativa $\Delta F/F_0$.

![Flujo de análisis](docs/flujo_analisis_pez_cebra.drawio.png)

## Contenido

```
├── analisis_datos.ipynb             análisis completo (comportamiento + fluorescencia)
├── scripts/
│   ├── detectar_estimulo.py         brillo del LED en cada frame -> ubicación de los estímulos
│   ├── czi_a_fotos_y_videos.py      lee los .czi y exporta fotos (.png) y videos (.avi)
│   └── fluorescencia_vs_tiempo.py   F y ΔF/F0 de cada video del confocal -> brillo.csv
├── docs/
│   ├── flujo_analisis_pez_cebra.drawio       diagrama editable (diagrams.net)
│   └── flujo_analisis_pez_cebra.drawio.png
├── requirements.txt
└── datos/                           (no se sube al repositorio, salvo amplitudes.csv)
```

## Instalación

Requiere Python 3.9 o más nuevo.

```bash
git clone <url del repositorio>
cd <carpeta del repositorio>
pip install -r requirements.txt
```

El tracking de la cola se hace con [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut), que se instala y se usa por separado (ver paso 2).

## Organización de los datos

Todo se lee desde una carpeta `datos/` junto al notebook:

```
datos/
├── videos/               videos de comportamiento: pezN-arrayM-....avi
├── tracker/              salida de DeepLabCut: pezN-arrayM-*.csv
├── brillo_por_frame/     salida de detectar_estimulo.py (se crea sola)
├── amplitudes.csv        corriente de cada estímulo (se escribe a mano)
└── fotos_confocal/       archivos .czi (pueden estar en subcarpetas)
    └── fotos_y_videos/   salida de los scripts del confocal (se crea sola)
```

**Nombres de los videos.** Tienen que empezar con `pezN-arrayM-`, por ejemplo `pez3-array1-10162026110645-0000.avi`. El notebook usa ese prefijo para emparejar el tracking, el brillo y las amplitudes. Un *array* es una tanda de estímulos aplicados a un pez.

**`amplitudes.csv`.** Una fila por (pez, array). Las columnas son `pez`, `array` y la amplitud de corriente, en mA, de cada estímulo en el orden en que se aplicaron. Si un array tiene menos estímulos, las columnas que sobran quedan vacías.

```
pez,array,a1,a2,a3,a4,a5,a6,a7
3,1,0.57,0.67,0.23,0.77,0.33,0.13,0.47
3,2,0.13,0.23,0.77,0.33,0.67,0.47,0.57
```

La misma corriente tiene que estar escrita siempre igual (por ejemplo, siempre `0.47`), porque el análisis agrupa los estímulos por ese valor.

## Uso

Los comandos se corren desde la carpeta del repositorio.

### 1. Detectar los estímulos

```bash
python scripts/detectar_estimulo.py datos/videos
```

Calcula el brillo medio de la región donde aparece el LED del estimulador (por defecto, el 20 % inferior izquierdo del frame) y guarda en `datos/brillo_por_frame/`:

- un CSV y un gráfico por video,
- `resumen_eventos.csv`, con una fila por estímulo detectado.

Conviene mirar los gráficos para confirmar que se detectó la cantidad correcta de estímulos. La región del LED y el umbral se ajustan al principio del script (`ROI_X`, `ROI_Y`, `N_SIGMAS`, `SALTO_MINIMO`).

### 2. Tracking de la cola con DeepLabCut

Se hace con DeepLabCut, por fuera de este repositorio. El modelo entrenado no está incluido. El notebook espera, por cada video, el CSV que exporta DeepLabCut (encabezado de 3 filas: *scorer*, *bodyparts*, *coords*), con puntos de la cola llamados `t1` a `t7`. El análisis usa uno solo de esos puntos, el que se elige en `TRAMO`. Los CSV van en `datos/tracker/`, con el mismo nombre que el video.

### 3. Fluorescencia del confocal

```bash
python scripts/fluorescencia_vs_tiempo.py datos/fotos_confocal
```

Lee todos los `.czi` con time-lapse y, para cada frame, calcula $F$, el promedio de intensidad de toda la imagen (proyección máxima si hay varios planos $z$). También calcula

$$\frac{\Delta F}{F_0} = 100\,\frac{F - F_0}{F_0}, \qquad F_0 = \text{percentil 10 de } F \text{ en cada video}.$$

Guarda `datos/fotos_confocal/fotos_y_videos/brillo/brillo.csv` y gráficos por video y por experimento.

Para ver los `.czi` como imágenes o videos (opcional):

```bash
python scripts/czi_a_fotos_y_videos.py datos/fotos_confocal
```

### 4. Análisis

Abrir `analisis_datos.ipynb` y correr las celdas en orden. Al principio del notebook hay una explicación detallada de cada paso. Cada sección tiene sus propios parámetros:

| Sección | Qué hace |
|---|---|
| 2–3. Parámetros y funciones globales | Lectura del tracking, velocidad de la cola, detección de los estímulos y asignación de amplitudes |
| 4. Análisis preliminar | Velocidad de la cola completa y alrededor de cada estímulo, por array y por amplitud |
| 5. Análisis general | Suavizado (Savitzky-Golay), respuesta a cada estímulo (velocidad media en los primeros `T_INT` s) y umbral de respuesta a partir de los momentos de reposo |
| 6. Probabilidad de respuesta | Fracción de ensayos que responden para cada corriente, con intervalo de Wilson, y probabilidad sin estímulo ($I = 0$) a partir de ventanas al azar |
| 7. Fluorescencia | $\Delta F/F_0$ de todos los ensayos del confocal |

## Autores

Estrada, Lola.
García Poultier, Facundo.
