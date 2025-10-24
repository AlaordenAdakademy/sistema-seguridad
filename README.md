# 🦺 Detector de EPP (Equipo de Protección Personal) 🛠️

## 🚀 Descripción

Esta aplicación utiliza **YOLO** para la detección en tiempo real de Equipos de Protección Personal (EPP) en video, tales como:

- 🥾 Botas  
- 🧤 Guantes  
- ⛑️ Casco  
- 🧍 Humano  
- 🦺 Chaleco reflectante  

El programa procesa video desde una cámara y muestra las detecciones con cajas de colores y etiquetas, ayudando a garantizar la seguridad en ambientes laborales.

---

## 📦 Tecnologías utilizadas

- Python 🐍  
- OpenCV 🖼️  
- Ultralytics YOLO 🎯  
- Tkinter (interfaz gráfica) 🖥️  
- PIL (Python Imaging Library) 🖼️  
- Threading para procesamiento en segundo plano 🧵  

---

## ⚙️ Dependencias

Para ejecutar este proyecto necesitas instalar las siguientes librerías de Python:


Puedes instalarlas fácilmente usando:

```bash
python3 -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🏃‍♂️ Cómo ejecutar el programa

1. Crea y activa el entorno virtual (ver arriba).
2. Instala las dependencias con `pip install -r requirements.txt`.
3. Ejecuta el archivo principal:

```bash
python Detectorv4.py
```
