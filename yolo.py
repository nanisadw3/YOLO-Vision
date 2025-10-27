#!/usr/bin/env python3

import cv2
from ultralytics import YOLO

# --- 1. CARGAR EL MODELO ---
# Cargar un modelo YOLOv8 pre-entrenado. 'yolov8n.pt' es el más pequeño y rápido.
# Otros modelos disponibles son: yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt
model = YOLO("yolov8n.pt")

# --- 2. INICIAR LA CÁMARA ---
# Usar VideoCapture para acceder a la cámara web (0 es usualmente la cámara por defecto)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: No se pudo abrir la cámara.")
    exit()

# --- 3. BUCLE DE DETECCIÓN EN TIEMPO REAL ---
while True:
    # Leer un frame de la cámara
    ret, frame = cap.read()
    if not ret:
        break

    # --- 4. REALIZAR LA DETECCIÓN ---
    # Pasar el frame al modelo para la detección de objetos.
    # El modelo devuelve una lista de objetos 'Results'.
    results = model(frame, verbose=False)  # verbose=False para no imprimir info extra

    # Obtener el primer objeto 'Results' de la lista
    result = results[0]

    # --- 5. PROCESAR Y VISUALIZAR RESULTADOS ---
    # Iterar sobre cada objeto detectado en el frame
    for box in result.boxes:
        # Obtener las coordenadas del recuadro (bounding box)
        # box.xyxy es un tensor de PyTorch, [0] para acceder a los datos
        coords = box.xyxy[0].tolist()
        x1, y1, x2, y2 = map(int, coords)

        # Obtener la clase del objeto y la confianza
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        # Obtener el nombre de la clase
        class_name = model.names[class_id]

        # Dibujar el recuadro y la etiqueta en el frame
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(
            frame,
            f"{class_name} {confidence:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 0, 0),
            2,
        )

    # Mostrar el frame con las detecciones
    cv2.imshow("Deteccion de Objetos con YOLOv8", frame)

    # Romper el bucle si se presiona la tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# --- 6. LIMPIEZA FINAL ---
cap.release()
cv2.destroyAllWindows()
