#!/usr/bin/env python3

import cv2

# llamamos al modelo LBPH creado
face_recognizer = cv2.face.LBPHFaceRecognizer_create()
# leemos el modelo creado
face_recognizer.read("modeloLBPH.xml")

# leemos el archivo de cascada
haar_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(haar_cascade_path)

# Creamos un diccionario con los nombres de las personas
person_names = {0: "Inaki"}

# Iniciamos la camara
camara = cv2.VideoCapture(0)
if not camara.isOpened():
    print("Error: No se pudo abrir la cámara.")
    exit()

print("Iniciando reconocimiento. Presiona 'q' para salir.")

while True:
    # Leemos la imagen de la camara
    res, frame = camara.read()
    if not res:
        break

    # Convertimos la imagen a grises
    grises = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detectamos rostros
    faces = face_detector.detectMultiScale(grises, scaleFactor=1.3, minNeighbors=5)

    for x, y, w, h in faces:
        rostro_recortado = grises[y : y + h, x : x + w]

        # Reconocemos el rostro
        label, confidence = face_recognizer.predict(rostro_recortado)

        # Mostramos el nombre del rostro
        nombre = "Desconocido"
        color = (0, 0, 255)
        # Mostramos el nombre del rostro si es Inaki
        if label == 0 and confidence < 70:
            nombre = person_names[label]
            color = (0, 255, 0)  # Verde para Inaki

        # Mostramos el nombre del rostro
        cv2.putText(
            frame, f"{nombre}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2
        )
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    cv2.imshow("Reconocimiento Facial", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

print("\nCerrando programa.")
camara.release()
cv2.destroyAllWindows()
