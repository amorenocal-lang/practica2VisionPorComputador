"""
Utilidades generales para el proyecto de registro de imágenes.

Este módulo contiene funciones de apoyo, validación de datos, 
y herramientas de visualización compartidas.

Autores: [Tu nombre]
Fecha: Octubre 2025
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Tuple, Dict, Optional, Any, Union
import os
import json
import pickle
from pathlib import Path
import logging
from datetime import datetime
import warnings


# Configuración de logging
def setup_logging(log_level: str = 'INFO', log_file: Optional[str] = None) -> logging.Logger:
    """
    Configura el sistema de logging.
    
    Args:
        log_level: Nivel de logging ('DEBUG', 'INFO', 'WARNING', 'ERROR')
        log_file: Archivo de log (opcional)
        
    Returns:
        Logger configurado
    """
    logger = logging.getLogger('image_registration')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Formato
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Handler para consola
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # Handler para archivo si se especifica
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


# Funciones de validación
def validate_image(image: np.ndarray) -> bool:
    """
    Valida que la imagen sea válida.
    
    Args:
        image: Array de imagen
        
    Returns:
        True si la imagen es válida
    """
    if image is None:
        return False
    
    if not isinstance(image, np.ndarray):
        return False
    
    if image.size == 0:
        return False
    
    if len(image.shape) < 2 or len(image.shape) > 3:
        return False
    
    return True


def validate_keypoints(keypoints: List) -> bool:
    """
    Valida que los keypoints sean válidos.
    
    Args:
        keypoints: Lista de keypoints
        
    Returns:
        True si los keypoints son válidos
    """
    if not keypoints:
        return False
    
    if not isinstance(keypoints, list):
        return False
    
    # Verificar que cada keypoint tenga la estructura correcta
    for kp in keypoints:
        if not hasattr(kp, 'pt'):
            return False
    
    return True


def validate_descriptors(descriptors: np.ndarray) -> bool:
    """
    Valida que los descriptores sean válidos.
    
    Args:
        descriptors: Array de descriptores
        
    Returns:
        True si los descriptores son válidos
    """
    if descriptors is None:
        return False
    
    if not isinstance(descriptors, np.ndarray):
        return False
    
    if descriptors.size == 0:
        return False
    
    if len(descriptors.shape) != 2:
        return False
    
    return True


# Funciones de E/S
def save_data(data: Any, filepath: str, format: str = 'pickle') -> bool:
    """
    Guarda datos en diferentes formatos.
    
    Args:
        data: Datos a guardar
        filepath: Ruta del archivo
        format: Formato ('pickle', 'json', 'numpy')
        
    Returns:
        True si se guardó exitosamente
    """
    try:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'pickle':
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)
        elif format == 'json':
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2, default=str)
        elif format == 'numpy':
            np.save(filepath, data)
        else:
            raise ValueError(f"Formato no soportado: {format}")
        
        return True
    except Exception as e:
        print(f"Error guardando datos: {e}")
        return False


def load_data(filepath: str, format: str = 'auto') -> Any:
    """
    Carga datos desde archivo.
    
    Args:
        filepath: Ruta del archivo
        format: Formato ('pickle', 'json', 'numpy', 'auto')
        
    Returns:
        Datos cargados o None si error
    """
    try:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Archivo no encontrado: {filepath}")
        
        if format == 'auto':
            ext = Path(filepath).suffix.lower()
            if ext == '.pkl':
                format = 'pickle'
            elif ext == '.json':
                format = 'json'
            elif ext == '.npy':
                format = 'numpy'
            else:
                format = 'pickle'
        
        if format == 'pickle':
            with open(filepath, 'rb') as f:
                return pickle.load(f)
        elif format == 'json':
            with open(filepath, 'r') as f:
                return json.load(f)
        elif format == 'numpy':
            return np.load(filepath)
        else:
            raise ValueError(f"Formato no soportado: {format}")
            
    except Exception as e:
        print(f"Error cargando datos: {e}")
        return None


# Funciones de visualización
def create_subplot_grid(images: List[np.ndarray], titles: List[str] = None,
                       figsize: Tuple[int, int] = (15, 10),
                       cols: int = 3) -> Tuple[plt.Figure, np.ndarray]:
    """
    Crea una grilla de subplots para múltiples imágenes.
    
    Args:
        images: Lista de imágenes
        titles: Lista de títulos (opcional)
        figsize: Tamaño de la figura
        cols: Número de columnas
        
    Returns:
        Tuple con figura y array de ejes
    """
    n_images = len(images)
    rows = (n_images + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    
    if n_images == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes.reshape(1, -1)
    
    axes = axes.flatten()
    
    for i, img in enumerate(images):
        if validate_image(img):
            if len(img.shape) == 3:
                axes[i].imshow(img)
            else:
                axes[i].imshow(img, cmap='gray')
            
            if titles and i < len(titles):
                axes[i].set_title(titles[i])
            
            axes[i].axis('off')
    
    # Ocultar ejes no utilizados
    for i in range(n_images, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    return fig, axes


def plot_keypoints_comparison(img1: np.ndarray, kp1: List, 
                            img2: np.ndarray, kp2: List,
                            titles: List[str] = None) -> plt.Figure:
    """
    Visualiza keypoints en dos imágenes lado a lado.
    
    Args:
        img1, img2: Imágenes
        kp1, kp2: Keypoints
        titles: Títulos para las imágenes
        
    Returns:
        Figura de matplotlib
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Imagen 1
    if len(img1.shape) == 3:
        ax1.imshow(img1)
    else:
        ax1.imshow(img1, cmap='gray')
    
    if validate_keypoints(kp1):
        for kp in kp1:
            ax1.plot(kp.pt[0], kp.pt[1], 'ro', markersize=3)
    
    ax1.set_title(titles[0] if titles else f"Imagen 1 - {len(kp1)} keypoints")
    ax1.axis('off')
    
    # Imagen 2
    if len(img2.shape) == 3:
        ax2.imshow(img2)
    else:
        ax2.imshow(img2, cmap='gray')
    
    if validate_keypoints(kp2):
        for kp in kp2:
            ax2.plot(kp.pt[0], kp.pt[1], 'ro', markersize=3)
    
    ax2.set_title(titles[1] if titles and len(titles) > 1 else f"Imagen 2 - {len(kp2)} keypoints")
    ax2.axis('off')
    
    plt.tight_layout()
    return fig


def plot_matches_detailed(img1: np.ndarray, kp1: List, 
                         img2: np.ndarray, kp2: List,
                         matches: List, num_matches: int = 50) -> plt.Figure:
    """
    Visualiza matches con información detallada.
    
    Args:
        img1, img2: Imágenes
        kp1, kp2: Keypoints
        matches: Lista de matches
        num_matches: Número máximo de matches a mostrar
        
    Returns:
        Figura de matplotlib
    """
    # Limitar número de matches
    matches_to_show = sorted(matches, key=lambda x: x.distance)[:num_matches]
    
    # Crear imagen combinada
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    if len(img1.shape) == 3:
        combined_img = np.zeros((max(h1, h2), w1 + w2, 3), dtype=img1.dtype)
        combined_img[:h1, :w1] = img1
        combined_img[:h2, w1:w1+w2] = img2
    else:
        combined_img = np.zeros((max(h1, h2), w1 + w2), dtype=img1.dtype)
        combined_img[:h1, :w1] = img1
        combined_img[:h2, w1:w1+w2] = img2
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 8))
    
    if len(combined_img.shape) == 3:
        ax.imshow(combined_img)
    else:
        ax.imshow(combined_img, cmap='gray')
    
    # Dibujar matches
    colors = plt.cm.rainbow(np.linspace(0, 1, len(matches_to_show)))
    
    for i, match in enumerate(matches_to_show):
        pt1 = kp1[match.queryIdx].pt
        pt2 = kp2[match.trainIdx].pt
        pt2_shifted = (pt2[0] + w1, pt2[1])
        
        # Línea conectando los puntos
        ax.plot([pt1[0], pt2_shifted[0]], [pt1[1], pt2_shifted[1]], 
               color=colors[i], linewidth=1, alpha=0.7)
        
        # Puntos
        ax.plot(pt1[0], pt1[1], 'o', color=colors[i], markersize=4)
        ax.plot(pt2_shifted[0], pt2_shifted[1], 'o', color=colors[i], markersize=4)
    
    ax.set_title(f"Matches detallados - {len(matches_to_show)} de {len(matches)} matches")
    ax.axis('off')
    
    plt.tight_layout()
    return fig


# Funciones de transformación geométrica
def apply_homography_to_points(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    """
    Aplica una homografía a un conjunto de puntos.
    
    Args:
        points: Array de puntos (Nx2)
        H: Matriz de homografía (3x3)
        
    Returns:
        Puntos transformados
    """
    if points.shape[1] != 2:
        raise ValueError("Los puntos deben tener 2 coordenadas")
    
    # Convertir a coordenadas homogéneas
    points_homo = np.column_stack([points, np.ones(len(points))])
    
    # Aplicar transformación
    transformed_homo = (H @ points_homo.T).T
    
    # Convertir de vuelta a coordenadas cartesianas
    transformed = transformed_homo[:, :2] / transformed_homo[:, 2:]
    
    return transformed


def compute_reprojection_error(pts1: np.ndarray, pts2: np.ndarray, 
                              H: np.ndarray) -> np.ndarray:
    """
    Calcula el error de reproyección para una homografía.
    
    Args:
        pts1, pts2: Puntos correspondientes
        H: Matriz de homografía
        
    Returns:
        Array de errores para cada punto
    """
    # Transformar puntos usando homografía
    pts2_pred = apply_homography_to_points(pts1, H)
    
    # Calcular errores euclideos
    errors = np.linalg.norm(pts2 - pts2_pred, axis=1)
    
    return errors


# Funciones de análisis de calidad
def analyze_image_quality(image: np.ndarray) -> Dict[str, float]:
    """
    Analiza la calidad de una imagen.
    
    Args:
        image: Imagen a analizar
        
    Returns:
        Diccionario con métricas de calidad
    """
    if not validate_image(image):
        return {'error': 'Imagen inválida'}
    
    # Convertir a escala de grises si es necesario
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # Métricas de calidad
    metrics = {}
    
    # Contraste (desviación estándar)
    metrics['contrast'] = float(np.std(gray))
    
    # Brillo promedio
    metrics['brightness'] = float(np.mean(gray))
    
    # Nitidez (varianza del Laplaciano)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    metrics['sharpness'] = float(np.var(laplacian))
    
    # Ruido estimado (mediana de gradientes altos)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    metrics['noise_estimate'] = float(np.median(gradient_magnitude))
    
    return metrics


def create_progress_callback(total_steps: int, description: str = "Procesando"):
    """
    Crea una función callback para mostrar progreso.
    
    Args:
        total_steps: Número total de pasos
        description: Descripción del proceso
        
    Returns:
        Función callback
    """
    def callback(current_step: int):
        progress = (current_step / total_steps) * 100
        print(f"\\r{description}: {progress:.1f}% ({current_step}/{total_steps})", end="", flush=True)
        if current_step == total_steps:
            print()  # Nueva línea al completar
    
    return callback


# Funciones de configuración
class Config:
    """Clase para manejar configuración del proyecto."""
    
    def __init__(self, config_file: str = None):
        """
        Inicializa la configuración.
        
        Args:
            config_file: Archivo de configuración JSON (opcional)
        """
        self.config = {
            'feature_detection': {
                'sift_features': 1000,
                'orb_features': 500,
                'akaze_threshold': 0.001
            },
            'matching': {
                'ratio_threshold': 0.7,
                'max_distance': 50.0
            },
            'registration': {
                'ransac_threshold': 5.0,
                'max_iterations': 1000,
                'confidence': 0.99
            },
            'blending': {
                'method': 'linear',
                'feather_width': 20
            },
            'measurement': {
                'uncertainty_threshold': 0.1,
                'min_references': 2
            }
        }
        
        if config_file and os.path.exists(config_file):
            self.load_config(config_file)
    
    def load_config(self, config_file: str):
        """Carga configuración desde archivo JSON."""
        try:
            with open(config_file, 'r') as f:
                loaded_config = json.load(f)
                self.config.update(loaded_config)
        except Exception as e:
            print(f"Error cargando configuración: {e}")
    
    def save_config(self, config_file: str):
        """Guarda configuración actual a archivo JSON."""
        try:
            with open(config_file, 'w') as f:
                json.dump(self.config, f, indent=2)
        except Exception as e:
            print(f"Error guardando configuración: {e}")
    
    def get(self, section: str, key: str = None):
        """Obtiene valor de configuración."""
        if key is None:
            return self.config.get(section, {})
        else:
            return self.config.get(section, {}).get(key)
    
    def set(self, section: str, key: str, value: Any):
        """Establece valor de configuración."""
        if section not in self.config:
            self.config[section] = {}
        self.config[section][key] = value


# Funciones de validación de resultados
def validate_registration_result(result_image: np.ndarray, 
                               original_images: List[np.ndarray],
                               min_overlap_ratio: float = 0.3) -> Dict[str, Any]:
    """
    Valida el resultado de un registro de imágenes.
    
    Args:
        result_image: Imagen resultado del registro
        original_images: Imágenes originales
        min_overlap_ratio: Ratio mínimo de solapamiento esperado
        
    Returns:
        Diccionario con validación
    """
    validation = {
        'valid': True,
        'issues': [],
        'warnings': [],
        'metrics': {}
    }
    
    if not validate_image(result_image):
        validation['valid'] = False
        validation['issues'].append("Imagen resultado inválida")
        return validation
    
    # Verificar dimensiones razonables
    h, w = result_image.shape[:2]
    total_original_area = sum(img.shape[0] * img.shape[1] for img in original_images)
    result_area = h * w
    
    if result_area < total_original_area * min_overlap_ratio:
        validation['warnings'].append("Área del resultado menor a la esperada")
    
    if result_area > total_original_area * 3:
        validation['warnings'].append("Área del resultado excesivamente grande")
    
    # Análisis de calidad
    quality_metrics = analyze_image_quality(result_image)
    validation['metrics']['quality'] = quality_metrics
    
    return validation


if __name__ == "__main__":
    # Ejemplos de uso
    print("Módulo de utilidades para registro de imágenes")
    
    # Configurar logging
    logger = setup_logging('INFO')
    logger.info("Sistema de logging configurado")
    
    # Crear configuración
    config = Config()
    print(f"Configuración SIFT features: {config.get('feature_detection', 'sift_features')}")
    
    # Crear imagen de prueba
    test_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
    
    # Analizar calidad
    quality = analyze_image_quality(test_image)
    print(f"Calidad de imagen - Contraste: {quality['contrast']:.2f}, Nitidez: {quality['sharpness']:.2f}")
    
    print("Utilidades cargadas correctamente")