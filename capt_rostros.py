#!/usr/bin/env python3

import cv2
import os

output_folder = "Rostros"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

camara = cv2.VideoCapture(0)

ruta_haarcascade = "/home/inaki/Documentos/Python/Open_CV/Cam/Reconociminto/venv/lib/python3.13/site-packages/cv2/data/haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(ruta_haarcascade)

print("Iniciando la captura de rostros. Presiona 'q' para salir.")
count = 0

while True:
    res, frame = camara.read()
    if not res:
        print("No se pudo capturar el frame de la cámara.")
        break

    grises = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(grises, scaleFactor=1.3, minNeighbors=5)

    for x, y, w, h in faces:
        # Recortar la región del rostro del frame a color
        rostro_recortado = frame[y : y + h, x : x + w]

        if rostro_recortado.size != 0:
            count += 1
            cv2.imwrite(f"{output_folder}/rostro_{count}.jpg", rostro_recortado)

        # faces es un areglo con las coordenadas del rostro
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Captura de Rostros", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

print(f"\nSe capturaron {count} rostros.")
camara.release()
cv2.destroyAllWindows()
