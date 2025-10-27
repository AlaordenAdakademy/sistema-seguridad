import os
import cv2
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from ultralytics import YOLO
from threading import Thread
from PIL import Image, ImageTk
import time
import numpy as np

# --- Configuración de Rutas y Modelos ---
ruta_base = os.path.dirname(os.path.abspath(__file__))
#ruta_modelo = os.path.join(ruta_base, 'Modelo-security.pt')
ruta_modelo = os.path.join(ruta_base, 'ppe.pt')
# Ruta del segundo modelo (Segmentación). Ajusta si el nombre del archivo es diferente.
ruta_modelo_seg = os.path.join(ruta_base, 'yolo11n.pt') 

# Verificar y cargar MODELO DE DETECCIÓN PRINCIPAL
if not os.path.exists(ruta_modelo):
    raise FileNotFoundError(f"Archivo de modelo de detección no encontrado: {ruta_modelo}")
modelo_det = YOLO(ruta_modelo)

# Verificar y cargar MODELO DE SEGMENTACIÓN
if os.path.exists(ruta_modelo_seg):
    try:
        modelo_seg = YOLO(ruta_modelo_seg)
        print(f"Modelo de Segmentación cargado: {ruta_modelo_seg}")
    except Exception as e:
        messagebox.showwarning("Advertencia de Modelo", f"No se pudo cargar el modelo de segmentación: {e}. Desactivando segmentación paralela.")
        modelo_seg = None
else:
    # Si el modelo de segmentación no existe, cargamos un modelo YOLOv8-seg de ejemplo si es necesario, o lo deshabilitamos.
    print(f"Advertencia: Modelo de Segmentación no encontrado: {ruta_modelo_seg}. La segmentación paralela está desactivada.")
    modelo_seg = None


colores = {
    # Colores para la visualización de las cajas
    'botas': (255, 0, 0),       # Rojo
    'guantes': (0, 255, 0),     # Verde
    'casco': (0, 0, 255),       # Azul
    'humano': (255, 255, 0),    # Cian/Amarillo (para diferenciarse de los EPP)
    'chaleco': (0, 255, 255)    # Amarillo
}

# Variables de control
captura_video = None
corriendo = False
umbral_confianza = 0.5
ANCHO_DISPLAY = 640
ALTO_DISPLAY = 480
INFERENCE_IMG_SIZE = 1280 
RUTA_VIDEOS_BASE = r"Videos" 

# --- Funciones de Procesamiento ---

def preprocesar_frame(frame):
    try:
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        suavizado = cv2.GaussianBlur(gris, (5, 5), 0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        frame_mejorado = clahe.apply(suavizado)
        return cv2.cvtColor(frame_mejorado, cv2.COLOR_GRAY2BGR)
    except cv2.error:
        return frame

def actualizar_umbral(event):
    global umbral_confianza
    umbral_confianza = slider_confianza.get() / 100
    label_confianza_valor.config(text=f"Umbral: {umbral_confianza:.2f}")

# --- Funciones de Control de Video ---

def iniciar_video_local():
    global captura_video, corriendo
    
    if corriendo:
        detener_video()
        
    ruta_video = filedialog.askopenfilename(
        initialdir=RUTA_VIDEOS_BASE,
        title="Selecciona un archivo de video local para analizar",
        filetypes=(("Archivos de video", "*.mp4;*.avi;*.mov;*.mkv"), ("Todos los archivos", "*.*"))
    )
    
    if not ruta_video:
        return
        
    captura_video = cv2.VideoCapture(ruta_video)
    if not captura_video.isOpened():
        messagebox.showerror("Error de Video", f"No se pudo abrir el archivo de video: {ruta_video}. Verifica códecs.")
        return

    corriendo = True
    boton_iniciar.config(state=tk.DISABLED)
    boton_parar.config(state=tk.NORMAL)
    
    Thread(target=procesar_video).start()

def detener_video():
    global corriendo, captura_video
    corriendo = False
    time.sleep(0.1) 

    if captura_video is not None:
        captura_video.release()
        captura_video = None
        
    boton_iniciar.config(state=tk.NORMAL)
    boton_parar.config(state=tk.DISABLED)
    etiqueta_video.configure(image=None)
    etiqueta_video.image = None

def procesar_video():
    """Bucle de detección con lógica simplificada y segmentación paralela."""
    global corriendo, umbral_confianza, ANCHO_DISPLAY, ALTO_DISPLAY, INFERENCE_IMG_SIZE, modelo_det, modelo_seg
    
    while corriendo:
        ret, frame = captura_video.read()
        
        if not ret:
            detener_video()
            messagebox.showinfo("Fin de Video", "El análisis del video local ha terminado.")
            break

        if frame is None or frame.size == 0:
            time.sleep(0.01)
            continue
            
        # Redimensionar el frame para la visualización (640x480)
        frame_visualizacion = cv2.resize(frame, (ANCHO_DISPLAY, ALTO_DISPLAY))
        
        # --- Detección Paralela (Segmentación) ---
        if modelo_seg:
            # Ejecutar el modelo de segmentación en el frame original
            resultados_seg = modelo_seg(frame, conf=umbral_confianza, imgsz=INFERENCE_IMG_SIZE, verbose=False)[0]
            
            if resultados_seg.masks is not None:
                # Dibujar las máscaras de segmentación en el frame de visualización
                # 1. Escalar las máscaras y superponer
                mask_scaled = resultados_seg.plot(boxes=False, conf=False, labels=False) # Plotear solo las máscaras en un fondo negro
                
                # Ajustar el tamaño del plot de YOLO a la visualización
                mask_scaled = cv2.resize(mask_scaled, (ANCHO_DISPLAY, ALTO_DISPLAY))
                
                # Crear una máscara booleana para la transparencia
                gray = cv2.cvtColor(mask_scaled, cv2.COLOR_BGR2GRAY)
                _, mask_bool = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
                
                # Invertir el color para superponer (opcional, ajusta si quieres el fondo negro)
                frame_visualizacion = cv2.addWeighted(frame_visualizacion, 0.7, mask_scaled, 0.3, 0)
        
        # --- Detección Principal (Cajas) ---
        resultados_det = modelo_det(frame, conf=umbral_confianza, imgsz=INFERENCE_IMG_SIZE, verbose=False)[0] 
        
        # Calcular la proporción de escala
        h_orig, w_orig = frame.shape[:2]
        w_scale = ANCHO_DISPLAY / w_orig
        h_scale = ALTO_DISPLAY / h_orig

        # Paso 1: Dibujar todas las detecciones de forma "libre"
        for resultado in resultados_det.boxes:
            clase_id = int(resultado.cls[0])
            confianza = float(resultado.conf[0])
            bbox = resultado.xyxy[0].cpu().numpy()
            nombre_clase = modelo_det.names[clase_id]
            
            if confianza > umbral_confianza:
                # TRASLADAR COORDENADAS: Aplicamos la escala al bounding box
                x1, y1, x2, y2 = bbox
                x1 = int(x1 * w_scale)
                y1 = int(y1 * h_scale)
                x2 = int(x2 * w_scale)
                y2 = int(y2 * h_scale)
                
                # Obtener el color de la clase o blanco por defecto
                color = colores.get(nombre_clase, (255, 255, 255))
                
                # Dibujar el bounding box con el color de la clase
                cv2.rectangle(frame_visualizacion, (x1, y1), (x2, y2), color, 2)
                
                # Mostrar el nombre de la clase
                texto = f"{nombre_clase} ({confianza:.2f})"
                cv2.putText(frame_visualizacion, texto, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
        # --- Actualizar Tkinter ---
        try:
            frame_rgb = cv2.cvtColor(frame_visualizacion, cv2.COLOR_BGR2RGB)
            imagen = ImageTk.PhotoImage(image=Image.fromarray(frame_rgb))
            
            ventana.after(0, lambda: [etiqueta_video.configure(image=imagen), setattr(etiqueta_video, 'image', imagen)])
            
        except Exception as e:
            print(f"Error al actualizar la imagen en Tkinter: {e}")
            time.sleep(0.01)
            
# --- Interfaz de Usuario (Tkinter) ---

# ... (El resto de la interfaz de usuario se mantiene igual) ...
ventana = tk.Tk()
ventana.title("Detección y Segmentación Paralela (Prueba Funcional)")
ventana.geometry("850x700")
ventana.configure(bg="#2e2e2e") 

frame_controles = tk.Frame(ventana, bg="#2e2e2e")
frame_controles.pack(pady=10)

label_fuente = tk.Label(frame_controles, text="Modo: Video Local Único", bg="#2e2e2e", fg="white", font=("Helvetica", 10))
label_fuente.grid(row=0, column=0, padx=5, pady=5)

label_confianza = tk.Label(frame_controles, text="Umbral de Confianza:", bg="#2e2e2e", fg="white", font=("Helvetica", 10))
label_confianza.grid(row=1, column=0, padx=5, pady=5)
slider_confianza = tk.Scale(frame_controles, from_=0, to=100, orient=tk.HORIZONTAL, length=200, bg="#4CAF50", fg="white", font=("Helvetica", 10), showvalue=0)
slider_confianza.set(50) 
slider_confianza.grid(row=1, column=1, padx=5, pady=5)
slider_confianza.bind("<Motion>", actualizar_umbral) 
slider_confianza.bind("<ButtonRelease-1>", actualizar_umbral)
label_confianza_valor = tk.Label(frame_controles, text=f"Umbral: {umbral_confianza:.2f}", bg="#2e2e2e", fg="white", font=("Helvetica", 10))
label_confianza_valor.grid(row=1, column=2, padx=5, pady=5)

boton_iniciar = tk.Button(frame_controles, text="Seleccionar Video e Iniciar", command=iniciar_video_local, bg="#4CAF50", fg="white", font=("Helvetica", 10), width=25)
boton_iniciar.grid(row=2, column=0, padx=5, pady=10)

boton_parar = tk.Button(frame_controles, text="Parar Análisis", command=detener_video, bg="#F44336", fg="white", font=("Helvetica", 10), width=25, state=tk.DISABLED)
boton_parar.grid(row=2, column=1, padx=5, pady=10)

frame_video = tk.Frame(ventana, bg="#1e1e1e", highlightbackground="#4CAF50", highlightthickness=2, width=ANCHO_DISPLAY, height=ALTO_DISPLAY)
frame_video.pack_propagate(False) 
frame_video.pack(pady=20, padx=10, fill=tk.BOTH, expand=True)
etiqueta_video = tk.Label(frame_video, bg="#1e1e1e")
etiqueta_video.pack(fill=tk.BOTH, expand=True)

def en_cerrar():
    detener_video()
    ventana.destroy()

ventana.protocol("WM_DELETE_WINDOW", en_cerrar)

ventana.mainloop()