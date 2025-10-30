#!/usr/bin/env python3
"""
Script de instalación y configuración automática para el proyecto de registro de imágenes.

Este script verifica las dependencias, configura el entorno y ejecuta pruebas básicas.

Autores: [Tu nombre]
Fecha: Octubre 2025
"""

import sys
import subprocess
import os
from pathlib import Path
import importlib
import json

def print_header():
    """Imprime el header del instalador."""
    print("=" * 64)
    print("    INSTALADOR - REGISTRO DE IMÁGENES DEL COMEDOR")
    print("     Fusión de Perspectivas y Medición del Mundo Real")
    print("=" * 64)
    print()

def check_python_version():
    """Verifica la versión de Python."""
    print("Verificando versión de Python...")
    
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"ERROR: Python {version.major}.{version.minor} no es compatible")
        print("   Se requiere Python 3.8 o superior")
        return False
    
    print(f"OK: Python {version.major}.{version.minor}.{version.micro} es compatible")
    return True

def install_package(package_name):
    """Instala un paquete usando pip."""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        return True
    except subprocess.CalledProcessError:
        return False

def check_and_install_dependencies():
    """Verifica e instala dependencias."""
    print("Verificando dependencias...")
    
    # Dependencias críticas
    critical_deps = {
        'numpy': 'numpy>=1.24.0',
        'cv2': 'opencv-python>=4.8.0',
        'matplotlib': 'matplotlib>=3.7.0',
        'scipy': 'scipy>=1.10.0',
        'sklearn': 'scikit-learn>=1.3.0',
        'pandas': 'pandas>=2.0.0',
        'seaborn': 'seaborn>=0.12.0'
    }
    
    missing_deps = []
    
    for module, package in critical_deps.items():
        try:
            importlib.import_module(module)
            print(f"OK: {module} está disponible")
        except ImportError:
            print(f"FALTA: {module} no está disponible")
            missing_deps.append(package)
    
    if missing_deps:
        print(f"\\nInstalando {len(missing_deps)} dependencias faltantes...")
        
        # Intentar instalar desde requirements.txt primero
        req_file = Path("requirements.txt")
        if req_file.exists():
            print("Instalando desde requirements.txt...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
                print("OK: Dependencias instaladas desde requirements.txt")
                return True
            except subprocess.CalledProcessError:
                print("AVISO: Error al instalar desde requirements.txt, intentando individualmente...")
        
        # Instalar individualmente
        for package in missing_deps:
            print(f"Instalando {package}...")
            if install_package(package):
                print(f"OK: {package} instalado correctamente")
            else:
                print(f"ERROR: Error instalando {package}")
                return False
    
    print("OK: Todas las dependencias están disponibles")
    return True

def verify_opencv_features():
    """Verifica que OpenCV tenga las características necesarias."""
    print("Verificando características de OpenCV...")
    
    try:
        import cv2
        print(f"OK: OpenCV versión: {cv2.__version__}")
        
        # Verificar SIFT
        try:
            sift = cv2.SIFT_create()
            print("OK: SIFT disponible")
        except:
            print("ERROR: SIFT no disponible - instalar opencv-contrib-python")
            return False
        
        # Verificar ORB
        try:
            orb = cv2.ORB_create()
            print("OK: ORB disponible")
        except:
            print("ERROR: ORB no disponible")
            return False
        
        # Verificar AKAZE
        try:
            akaze = cv2.AKAZE_create()
            print("OK: AKAZE disponible")
        except:
            print("ERROR: AKAZE no disponible")
            return False
        
        return True
        
    except ImportError:
        print("ERROR: OpenCV no está instalado")
        return False

def create_sample_data():
    """Crea datos de ejemplo si no existen imágenes reales."""
    print("📸 Verificando datos de ejemplo...")
    
    data_dir = Path("data/original")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Verificar si hay imágenes reales
    image_files = list(data_dir.glob("*.jpg")) + list(data_dir.glob("*.png"))
    
    if len(image_files) >= 3:
        print(f"OK: Encontradas {len(image_files)} imágenes reales")
        return True
    
    print("Creando imágenes de ejemplo...")
    
    try:
        import numpy as np
        import cv2
        
        # Crear tres imágenes de ejemplo del comedor
        base_img = np.zeros((600, 800, 3), dtype=np.uint8)
        
        # Elementos del comedor
        # Mesa
        cv2.rectangle(base_img, (200, 300), (600, 450), (139, 69, 19), -1)
        
        # Cuadro de la Virgen
        cv2.rectangle(base_img, (50, 50), (200, 280), (255, 215, 0), -1)
        cv2.rectangle(base_img, (65, 65), (185, 265), (255, 255, 255), -1)
        cv2.putText(base_img, "Virgen", (80, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(base_img, "117cm", (80, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        # Sillas
        cv2.circle(base_img, (150, 375), 40, (101, 67, 33), -1)
        cv2.circle(base_img, (650, 375), 40, (101, 67, 33), -1)
        
        # Ventana
        cv2.rectangle(base_img, (650, 50), (750, 200), (173, 216, 230), -1)
        
        # Crear tres vistas diferentes
        for i in range(3):
            # Aplicar transformaciones diferentes
            center = (400, 300)
            angle = [-5, 0, 5][i]
            scale = [0.95, 1.0, 0.98][i]
            
            M = cv2.getRotationMatrix2D(center, angle, scale)
            M[0, 2] += [20, 0, -15][i]  # Desplazamiento x
            M[1, 2] += [10, 0, -8][i]   # Desplazamiento y
            
            img = cv2.warpAffine(base_img, M, (800, 600))
            
            # Añadir etiqueta
            cv2.putText(img, f"Vista {i+1}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Marcar mesa con dimensiones
            if i == 0:  # Solo en la primera imagen
                cv2.putText(img, "161.1cm", (350, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Guardar imagen
            filename = data_dir / f"comedor_vista_{i+1}.jpg"
            cv2.imwrite(str(filename), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print(f"OK: Creada: {filename}")
        
        print("OK: Imágenes de ejemplo creadas correctamente")
        return True
        
    except Exception as e:
        print(f"ERROR: Error creando imágenes de ejemplo: {e}")
        return False

def verify_project_structure():
    """Verifica la estructura del proyecto."""
    print("Verificando estructura del proyecto...")
    
    required_dirs = [
        "src",
        "data/original",
        "data/synthetic", 
        "notebooks",
        "results/figures",
        "results/measurements",
        "tests"
    ]
    
    required_files = [
        "README.md",
        "requirements.txt",
        "config.json",
        "src/__init__.py",
        "src/feature_detection.py",
        "src/matching.py",
        "src/registration.py",
        "src/measurement.py",
        "src/utils.py"
    ]
    
    all_good = True
    
    # Verificar directorios
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"OK: {dir_path}/")
        else:
            print(f"CREAR: {dir_path}/ - creando...")
            path.mkdir(parents=True, exist_ok=True)
    
    # Verificar archivos
    for file_path in required_files:
        path = Path(file_path)
        if path.exists():
            print(f"OK: {file_path}")
        else:
            print(f"FALTA: {file_path} - faltante")
            all_good = False
    
    return all_good

def run_basic_tests():
    """Ejecuta pruebas básicas del sistema."""
    print("🧪 Ejecutando pruebas básicas...")
    
    try:
        # Probar imports básicos
        import numpy as np
        import cv2
        import matplotlib.pyplot as plt
        
        # Probar creación de imagen
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(test_img, (10, 10), (50, 50), (255, 255, 255), -1)
        
        # Probar detector SIFT
        gray = cv2.cvtColor(test_img, cv2.COLOR_RGB2GRAY)
        sift = cv2.SIFT_create()
        kp, desc = sift.detectAndCompute(gray, None)
        
        print("OK: Imports básicos funcionando")
        print("OK: Creación de imágenes funcionando")
        print(f"OK: SIFT funcionando ({len(kp)} keypoints detectados)")
        
        return True
        
    except Exception as e:
        print(f"ERROR: Error en pruebas básicas: {e}")
        return False

def show_next_steps():
    """Muestra los siguientes pasos."""
    print("\\nSIGUIENTES PASOS:")
    print("=" * 50)
    print("1. Abrir Jupyter Notebook:")
    print("   jupyter notebook notebooks/01_exploratory_analysis.ipynb")
    print()
    print("2. Ejecutar análisis exploratorio completo")
    print()
    print("3. Ejecutar validación sintética:")
    print("   jupyter notebook notebooks/02_synthetic_validation.ipynb")
    print()
    print("4. Ejecutar pipeline principal:")
    print("   jupyter notebook notebooks/03_main_pipeline.ipynb")
    print()
    print("5. Ejecutar pruebas:")
    print("   python tests/test_feature_detection.py")
    print()
    print("Para más información, consultar README.md")

def main():
    """Función principal del instalador."""
    print_header()
    
    success = True
    
    # 1. Verificar Python
    if not check_python_version():
        success = False
    
    # 2. Verificar e instalar dependencias
    if success and not check_and_install_dependencies():
        success = False
    
    # 3. Verificar OpenCV
    if success and not verify_opencv_features():
        success = False
    
    # 4. Verificar estructura del proyecto
    if success and not verify_project_structure():
        success = False
    
    # 5. Crear datos de ejemplo
    if success and not create_sample_data():
        success = False
    
    # 6. Ejecutar pruebas básicas
    if success and not run_basic_tests():
        success = False
    
    print("\\n" + "=" * 60)
    
    if success:
        print("¡INSTALACIÓN COMPLETADA EXITOSAMENTE!")
        print("El sistema está listo para usar")
        show_next_steps()
    else:
        print("INSTALACIÓN INCOMPLETA")
        print("Revisar los errores anteriores y ejecutar nuevamente")
    
    print("\\n¡Gracias por usar nuestro sistema de registro de imágenes!")

if __name__ == "__main__":
    main()