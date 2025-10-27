#!/usr/bin/env python3

import os
import cv2
import numpy as np

datapath = "Rostros"
if not os.path.exists(datapath):
    print(
        "No se encontro la carpeta de rostros. Asegúrate de que exista y contenga las imágenes."
    )
    exit()

labels = []
faceData = []
label = 0

print("Leyendo imágenes...")
for fileName in os.listdir(datapath):
    # Obtener el nombre completo de la imagen (ruta)
    imagePath = os.path.join(datapath, fileName)

    # Leer la imagen y convertirla a escala de grises
    image = cv2.imread(imagePath, 0)

    # Si la imagen se leyó correctamente, agregarla a las listas
    if image is not None:
        faceData.append(image)
        labels.append(label)

print(f"Se encontraron {len(np.unique(labels))} personas en {len(faceData)} imágenes.")

# Esta linea de codigo crea el modelo
face_recognizer = cv2.face.LBPHFaceRecognizer_create()

print("Entrenando el reconocedor...")

# Le pasamos los datos al modelo para que aprenda
face_recognizer.train(faceData, np.array(labels))

# Le damos nombre al modelo
model_path = "modeloLBPH.xml"

# Guardamos el modelo
face_recognizer.write(model_path)
print(f"Modelo guardado en: {model_path}")
