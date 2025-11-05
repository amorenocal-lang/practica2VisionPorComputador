# Registro de Imágenes del Comedor - Fusión de Perspectivas

## Descripción del Proyecto

Este proyecto implementa un **pipeline completo de registro de imágenes** para fusionar múltiples perspectivas de un comedor y realizar **mediciones métricas del mundo real**. Utilizamos técnicas avanzadas de visión por computador para crear una vista unificada a partir de tres fotografías tomadas desde diferentes posiciones.

### Objetivos Principales

1. **Registrar y fusionar** tres imágenes del comedor en una vista coherente
2. **Calibrar el sistema** usando objetos de referencia con dimensiones conocidas
3. **Implementar herramientas de medición** métrica interactiva
4. **Validar el pipeline** con imágenes sintéticas

### Objetos de Referencia

- **Cuadro de la Virgen de Guadalupe**: altura = **117 cm**
- **Mesa**: ancho = **161.1 cm**

---

## Instalación y Configuración

### Requisitos del Sistema

- Python 3.8 o superior
- OpenCV 4.8+
- NumPy, SciPy, Matplotlib
- Jupyter Notebook

### Instalación

1. **Clonar el repositorio:**
```bash
git clone https://github.com/amorenocal-lang/proyecto-registro-imagenes/.git
cd proyecto-registro-imagenes/
```

2. **Crear entorno virtual:**
```bash
python -m venv venv
# Windows
venv\\Scripts\\activate
# Linux/Mac
source venv/bin/activate
```

3. **Instalar dependencias:**
```bash
pip install -r requirements.txt
```

4. **Verificar instalación:**
```bash
python -c "import cv2, numpy, matplotlib; print('✅ Instalación correcta')"
```

---

## 📁 Estructura del Proyecto

```
proyecto-registro-imagenes//
├── README.md                    # Este archivo
├── requirements.txt             # Dependencias del proyecto
├── data/
│   ├── original/                # Imágenes originales del comedor
│   └── synthetic/               # Imágenes sintéticas para validación
├── src/
│   ├── __init__.py              # Inicialización del paquete
│   ├── feature_detection.py     # Detectores SIFT, ORB, AKAZE, BRISK
│   ├── matching.py              # Emparejamiento robusto de características
│   ├── registration.py          # Estimación de homografías y fusión
│   ├── measurement.py           # Calibración métrica y mediciones
│   └── utils.py                 # Utilidades y funciones de apoyo
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb     # Análisis exploratorio
│   ├── 02_synthetic_validation.ipynb     # Validación con imágenes sintéticas
│   └── 03_main_pipeline.ipynb            # Pipeline principal completo
├── results/
│   ├── figures/                 # Gráficas y visualizaciones
│   └── measurements/            # Resultados de mediciones
└── tests/                       # Pruebas unitarias (opcional)
```

---

## Uso del Sistema

### 1. Análisis Exploratorio

Comienza ejecutando el análisis exploratorio para entender las características de las imágenes:

```bash
jupyter notebook notebooks/01_exploratory_analysis.ipynb
```

**Este notebook incluye:**
- Carga y análisis de las imágenes del comedor
- Métricas de calidad (contraste, nitidez, entropía)
- Comparación de detectores de características
- Análisis inicial de correspondencias
- Recomendaciones para el pipeline

### 2. Validación Sintética

Valida el pipeline con imágenes sintéticas donde conoces la verdad de referencia:

```bash
jupyter notebook notebooks/02_synthetic_validation.ipynb
```

**Características:**
- Generación de imágenes sintéticas con transformaciones conocidas
- Comparación de transformaciones estimadas vs. reales
- Cálculo de métricas de error (RMSE, error angular)
- Optimización de parámetros

### 3. Pipeline Principal

Ejecuta el pipeline completo de registro y medición:

```bash
jupyter notebook notebooks/03_main_pipeline.ipynb
```

**Funcionalidades:**
- 🔄 Registro automático de las tres imágenes
- Fusión con técnicas de blending suave
- Calibración usando objetos de referencia
- Herramienta interactiva de medición
- Análisis de incertidumbre

---

## Uso Programático

### Ejemplo Básico

```python
from src import FeatureDetectionManager, MatchingManager, ImageRegistrar
from src import MetricCalibrator, InteractiveMeasurementTool

# 1. Cargar imágenes
images = load_images(['img1.jpg', 'img2.jpg', 'img3.jpg'])

# 2. Detectar características
detector = FeatureDetectionManager()
features = [detector.detect_features(img, 'sift') for img in images]

# 3. Emparejar características
matcher = MatchingManager()
matches = matcher.match_descriptors(features[0][1], features[1][1])

# 4. Registrar imágenes
registrar = ImageRegistrar()
result, info = registrar.register_image_pair(images[0], images[1], 
                                           pts1, pts2)

# 5. Calibrar sistema
calibrator = MetricCalibrator()
calibrator.add_reference_object("Cuadro", 117, 20, [(x1,y1), (x2,y2)])

# 6. Medir interactivamente
tool = InteractiveMeasurementTool(result, calibrator)
tool.start_interactive_session()
```

### Configuración Avanzada

```python
from src import Config

# Cargar configuración personalizada
config = Config('config.json')

# Ajustar parámetros
config.set('feature_detection', 'sift_features', 1500)
config.set('matching', 'ratio_threshold', 0.75)
config.set('registration', 'ransac_threshold', 3.0)

# Guardar configuración
config.save_config('config_custom.json')
```

---

## Resultados Esperados

### Métricas de Calidad

- **RMSE de registro**: < 2.0 píxeles
- **Tasa de inliers**: > 70%
- **Precisión de medición**: ± 2-5 cm (dependiendo de la distancia)

### Visualizaciones Generadas

1. **Análisis de calidad de imágenes**
2. **Comparación de detectores de características**
3. **Matriz de correspondencias**
4. **Proceso de fusión paso a paso**
5. **Resultado final con mediciones**

---

## Testing y Validación

### Ejecutar Pruebas

```bash
# Pruebas básicas
python -m pytest tests/ -v

# Pruebas con cobertura
python -m pytest tests/ --cov=src --cov-report=html
```

### Validación Manual

```python
# Verificar detección de características
python src/feature_detection.py

# Probar emparejamiento
python src/matching.py

# Validar registro
python src/registration.py
```

---

## Extensiones y Puntos Extra

### Implementadas

- ✅ **Detector personalizado** basado en esquinas de Harris
- ✅ **Múltiples técnicas de blending** (linear, feather, multiband)
- ✅ **Análisis exhaustivo de incertidumbre**
- ✅ **Configuración flexible** con archivos JSON

### Por Implementar (Puntos Extra)

- 🎬 **Video animado** del proceso de registro
- 🌐 **Interfaz web interactiva** para mediciones
- **Extensión a registro 3D** con estimación de estructura
- **Bundle adjustment** para optimización global

---

## 📚 Referencias Técnicas

1. **Lowe, D.G. (2004)** - "Distinctive Image Features from Scale-Invariant Keypoints"
2. **Hartley, R. & Zisserman, A.** - "Multiple View Geometry in Computer Vision"
3. **Szeliski, R.** - "Computer Vision: Algorithms and Applications"
4. **OpenCV Documentation** - Feature Detection and Description
5. **Brown, M. & Lowe, D.G. (2007)** - "Automatic Panoramic Image Stitching"

---

## 🤝 Contribución

### Workflow de Desarrollo

1. Fork del repositorio
2. Crear branch para feature: `git checkout -b feature/nueva-funcionalidad`
3. Commit cambios: `git commit -am 'Agregar nueva funcionalidad'`
4. Push al branch: `git push origin feature/nueva-funcionalidad`
5. Crear Pull Request

### Estándares de Código

- **PEP 8** para estilo de Python
- **Docstrings** para todas las funciones públicas
- **Type hints** para mejor documentación
- **Pruebas unitarias** para funcionalidades críticas

---

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Ver `LICENSE` para más detalles.

---

## 👥 Autores

- **Andres Felipe Moreno Calle**
- **David Giraldo Valencia**
- **Juan Pablo Palacio Perez**
- **Victor Manuel Velasquez Cabeza** 

---

## 🙏 Agradecimientos

- **Profesor Juan David Ospina Arango** por proporcionar las imágenes del comedor
- **OpenCV Community** por las excelentes herramientas
- **Universidad Nacional** por el apoyo académico

---

## Troubleshooting

### Problemas Comunes

**Error: "cv2 not found"**
```bash
pip install opencv-python opencv-contrib-python
```

**Error: "SIFT not available"**
```bash
pip install opencv-contrib-python==4.8.0.74
```

**Memoria insuficiente:**
- Reducir resolución de imágenes
- Limitar número de características detectadas
- Usar `gc.collect()` entre procesos

**Poor registration results:**
- Verificar solapamiento entre imágenes
- Ajustar parámetros de RANSAC
- Probar diferentes detectores
- Mejorar calidad de las imágenes

---

**¡Gracias por usar nuestro sistema de registro de imágenes!**
