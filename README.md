# 🏎️ SynthPlate Generator

**SynthPlate Generator** es un pipeline de alto rendimiento en Python diseñado para la generación masiva de datasets sintéticos de placas vehiculares. 

Este proyecto está específicamente construido para acelerar el entrenamiento de modelos de Visión por Computadora y Machine Learning, proporcionando no solo imágenes realistas, sino también etiquetas precisas (bounding boxes) y máscaras de segmentación generadas proceduralmente.

![Results](preview.png)
---

## 🧠 Casos de Uso en Machine Learning

El generador está optimizado para proveer datos listos para entrenar diversas arquitecturas de IA:

* **Detección de Objetos (Bounding Boxes):** Entrena modelos como YOLO, SSD o Faster R-CNN para detectar la ubicación exacta de cada letra/número utilizando las coordenadas del archivo `.json`.
* **Reconocimiento Óptico de Caracteres (OCR) / Clasificación:** Extrae imágenes de caracteres individuales usando los bounding boxes para entrenar clasificadores (ResNet, VGG) o sistemas secuenciales (CRNN + CTC).
* **Segmentación Semántica / Image-to-Image:** Utiliza el par de imagen final y máscara binaria (`_mask.png`) para entrenar arquitecturas como **U-Net** o **Pix2Pix**, enseñando al modelo a aislar únicamente el texto de la placa ignorando el fondo, suciedad y reflejos.

---

## 🗂️ Formato de Salida (Output)

Por cada placa generada (ej. texto `ABC-123`), el sistema exporta un conjunto de 4 archivos perfectamente alineados:

1.  `ABC-123.jpg`: **Imagen Final Aumentada.** Contiene transformaciones realistas incluyendo perspectiva, ruido, desenfoque (blur), oclusiones y variaciones de iluminación.
2.  `ABC-123_clean.png`: **Imagen Limpia (Ground Truth Visual).** Contiene la deformación geométrica (warping), pero sin el ruido, oclusiones ni compresión JPEG.
3.  `ABC-123_mask.png`: **Máscara Binaria.** Una imagen de un solo canal donde el texto está segmentado del fondo.
4.  `ABC-123.json`: **Anotaciones.** Un archivo estructurado con la etiqueta de cada carácter y su caja delimitadora espacial.

**Ejemplo del formato JSON generado:**
```json
[
  {
    "char": "A",
    "bbox_xywh": [15, 40, 45, 60]
  },
  {
    "char": "B",
    "bbox_xywh": [65, 42, 43, 58]
  }
]
```

---

## 🚀 Características Técnicas Principales

* **Procesamiento Paralelo (Multiprocessing):** Escala automáticamente a todos los núcleos de tu CPU para generar cientos de miles de imágenes en minutos.
* **Sistema de Caché RAM:** Optimización extrema de I/O mediante la precarga de fuentes (`.ttf`, `.otf`) y plantillas base en memoria (Cache de workers).
* **Augmentations Vectorizados:** Transformaciones geométricas y de color aplicadas utilizando OpenCV (`cv2`) para máximo rendimiento.
* **Texto Aleatorio y Realista:** Probabilidad del 50% de inyectar texto a color. Múltiples formatos de placas configurables (`LLL-NN-NN`, `A-NNN-LLL`, etc.).
* **Manejo de Sombras y Oclusiones:** Generación de manchas, suciedad y variaciones de contraste/brillo para evitar el sobreajuste (overfitting) de los modelos.

---

## 🛠️ Estructura de Directorios

Antes de ejecutar el script, asegúrate de tener la siguiente estructura de carpetas configurada:

* `fonts/`: Directorio donde debes colocar tus fuentes Tipográficas (`.ttf`, `.otf`).
* `plantillas_generadas/`: Directorio con imágenes de fondos de placas vacías (`.jpg`, `.png`).
* `Dataset/synthetic/`: Directorio de salida (se crea automáticamente) donde se guardarán los resultados.

*Rutas configurables en la sección de "Constantes Globales" del script.*

---

## ⚙️ Guía de Uso

1.  **Instala las dependencias necesarias:**
    ```bash
    pip install Pillow numpy opencv-python tqdm
    ```

2.  **Configura el volumen de datos:**
    Abre el script y modifica la variable `CANTIDAD_DATASET` (por defecto está en `100,000`).

3.  **Ejecuta el generador:**
    ```bash
    python generator.py
    ```
    *El script detectará automáticamente los hilos de tu CPU y comenzará la barra de progreso.*

> **Nota de Rendimiento:** Si experimentas problemas de memoria RAM debido a un exceso de plantillas pesadas, puedes limitar el número de workers pasándole un valor explícito a la función principal: `generar_dataset_paralelo(CANTIDAD_DATASET, num_workers=4)`.
