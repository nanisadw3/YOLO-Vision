# Detección de Objetos en Tiempo Real con YOLOv8 y OpenCV

Este proyecto utiliza el modelo YOLOv8 para realizar la detección de objetos en tiempo real a través de una cámara web, utilizando la biblioteca OpenCV para la captura y visualización de imágenes.

## Requisitos

- Python 3.8 o superior
- pip (manejador de paquetes de Python)
- Una cámara web conectada

## Instalación

1.  **Clona el repositorio:**
    ```bash
    git clone <URL_DEL_REPOSITORIO>
    cd <NOMBRE_DEL_REPOSITORIO>/Yolo
    ```

2.  **Crea un entorno virtual (recomendado):**
    ```bash
    python -m venv venv
    ```

3.  **Activa el entorno virtual:**
    -   En Windows:
        ```bash
        .\venv\Scripts\activate
        ```
    -   En macOS y Linux:
        ```bash
        source venv/bin/activate
        ```

4.  **Instala las dependencias:**
    El archivo `yolov8n.pt` ya está incluido. Solo necesitas instalar las bibliotecas de Python:
    ```bash
    pip install -r requirements.txt
    ```

## Uso

Una vez que hayas instalado las dependencias, simplemente ejecuta el script de Python:

```bash
python yolo.py
```

Se abrirá una ventana mostrando la imagen de tu cámara web con los objetos detectados en tiempo real. Para detener la ejecución, presiona la tecla **'q'**.

