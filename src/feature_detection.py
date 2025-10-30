"""
Módulo para detección de características en imágenes.

Este módulo implementa diferentes algoritmos de detección de características como SIFT, ORB, 
AKAZE, y otros detectores para el proyecto de registro de imágenes.

Autores: [Tu nombre]
Fecha: Octubre 2025
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod


class FeatureDetector(ABC):
    """Clase base abstracta para detectores de características."""
    
    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """
        Detecta puntos clave y calcula descriptores.
        
        Args:
            image: Imagen en escala de grises
            
        Returns:
            Tuple con keypoints y descriptores
        """
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Retorna el nombre del detector."""
        pass


class SIFTDetector(FeatureDetector):
    """Detector SIFT (Scale-Invariant Feature Transform)."""
    
    def __init__(self, nfeatures: int = 0, nOctaveLayers: int = 3, 
                 contrastThreshold: float = 0.04, edgeThreshold: float = 10, 
                 sigma: float = 1.6):
        """
        Inicializa el detector SIFT.
        
        Args:
            nfeatures: Número máximo de características a retener (0 = todas)
            nOctaveLayers: Número de capas en cada octava
            contrastThreshold: Umbral de contraste para filtrar características débiles
            edgeThreshold: Umbral para filtrar características de borde
            sigma: Sigma del filtro gaussiano inicial
        """
        self.detector = cv2.SIFT_create(
            nfeatures=nfeatures,
            nOctaveLayers=nOctaveLayers,
            contrastThreshold=contrastThreshold,
            edgeThreshold=edgeThreshold,
            sigma=sigma
        )
    
    def detect_and_compute(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """Detecta características SIFT."""
        keypoints, descriptors = self.detector.detectAndCompute(image, None)
        return list(keypoints) if keypoints else [], descriptors
    
    def get_name(self) -> str:
        return "SIFT"


class ORBDetector(FeatureDetector):
    """Detector ORB (Oriented FAST and Rotated BRIEF)."""
    
    def __init__(self, nfeatures: int = 500, scaleFactor: float = 1.2, 
                 nlevels: int = 8, edgeThreshold: int = 31, 
                 firstLevel: int = 0, WTA_K: int = 2, 
                 patchSize: int = 31, fastThreshold: int = 20):
        """
        Inicializa el detector ORB.
        
        Args:
            nfeatures: Número máximo de características
            scaleFactor: Factor de escala de la pirámide
            nlevels: Número de niveles de la pirámide
            edgeThreshold: Tamaño del borde donde no se detectan características
            firstLevel: Nivel inicial de la pirámide
            WTA_K: Número de puntos que producen cada elemento del descriptor BRIEF
            patchSize: Tamaño del parche usado por el descriptor BRIEF
            fastThreshold: Umbral FAST
        """
        self.detector = cv2.ORB_create(
            nfeatures=nfeatures,
            scaleFactor=scaleFactor,
            nlevels=nlevels,
            edgeThreshold=edgeThreshold,
            firstLevel=firstLevel,
            WTA_K=WTA_K,
            patchSize=patchSize,
            fastThreshold=fastThreshold
        )
    
    def detect_and_compute(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """Detecta características ORB."""
        keypoints, descriptors = self.detector.detectAndCompute(image, None)
        return list(keypoints) if keypoints else [], descriptors
    
    def get_name(self) -> str:
        return "ORB"


class AKAZEDetector(FeatureDetector):
    """Detector AKAZE (Accelerated-KAZE)."""
    
    def __init__(self, descriptor_type=cv2.AKAZE_DESCRIPTOR_MLDB, 
                 descriptor_size: int = 0, descriptor_channels: int = 3,
                 threshold: float = 0.001, nOctaves: int = 4, 
                 nOctaveLayers: int = 4, diffusivity=cv2.KAZE_DIFF_PM_G2):
        """
        Inicializa el detector AKAZE.
        
        Args:
            descriptor_type: Tipo de descriptor
            descriptor_size: Tamaño del descriptor (0 = por defecto)
            descriptor_channels: Número de canales del descriptor
            threshold: Umbral del detector
            nOctaves: Número de octavas
            nOctaveLayers: Número de capas por octava
            diffusivity: Tipo de difusividad
        """
        self.detector = cv2.AKAZE_create(
            descriptor_type=descriptor_type,
            descriptor_size=descriptor_size,
            descriptor_channels=descriptor_channels,
            threshold=threshold,
            nOctaves=nOctaves,
            nOctaveLayers=nOctaveLayers,
            diffusivity=diffusivity
        )
    
    def detect_and_compute(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """Detecta características AKAZE."""
        keypoints, descriptors = self.detector.detectAndCompute(image, None)
        return keypoints, descriptors
    
    def get_name(self) -> str:
        return "AKAZE"


class BRISKDetector(FeatureDetector):
    """Detector BRISK (Binary Robust Invariant Scalable Keypoints)."""
    
    def __init__(self, thresh: int = 30, octaves: int = 3, 
                 patternScale: float = 1.0):
        """
        Inicializa el detector BRISK.
        
        Args:
            thresh: Umbral AGAST
            octaves: Número de octavas de detección
            patternScale: Factor de escala del patrón de muestreo
        """
        self.detector = cv2.BRISK_create(
            thresh=thresh,
            octaves=octaves,
            patternScale=patternScale
        )
    
    def detect_and_compute(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """Detecta características BRISK."""
        keypoints, descriptors = self.detector.detectAndCompute(image, None)
        return keypoints, descriptors
    
    def get_name(self) -> str:
        return "BRISK"


class CustomCornerDetector(FeatureDetector):
    """
    Detector personalizado basado en esquinas de Harris.
    Implementación para puntos extra.
    """
    
    def __init__(self, max_corners: int = 1000, quality_level: float = 0.01,
                 min_distance: float = 10, block_size: int = 3, 
                 use_harris: bool = True, k: float = 0.04):
        """
        Inicializa el detector personalizado.
        
        Args:
            max_corners: Número máximo de esquinas
            quality_level: Parámetro de calidad mínima
            min_distance: Distancia mínima entre esquinas
            block_size: Tamaño de la ventana para el cálculo
            use_harris: Si usar detector Harris o Shi-Tomasi
            k: Parámetro libre del detector Harris
        """
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.block_size = block_size
        self.use_harris = use_harris
        self.k = k
    
    def detect_and_compute(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """Detecta esquinas y calcula descriptores SIFT."""
        # Detectar esquinas
        corners = cv2.goodFeaturesToTrack(
            image,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            blockSize=self.block_size,
            useHarrisDetector=self.use_harris,
            k=self.k
        )
        
        if corners is None:
            return [], np.array([])
        
        # Convertir a KeyPoints
        keypoints = [cv2.KeyPoint(x=float(pt[0][0]), y=float(pt[0][1]), size=20) 
                    for pt in corners]
        
        # Calcular descriptores SIFT para los puntos detectados
        sift = cv2.SIFT_create()
        keypoints, descriptors = sift.compute(image, keypoints)
        
        return keypoints, descriptors
    
    def get_name(self) -> str:
        return "Custom Harris/Shi-Tomasi"


class FeatureDetectionManager:
    """Gestor principal para detección de características."""
    
    def __init__(self):
        """Inicializa el gestor con detectores disponibles."""
        self.detectors = {
            'sift': SIFTDetector(),
            'orb': ORBDetector(),
            'akaze': AKAZEDetector(),
            'brisk': BRISKDetector(),
            'custom': CustomCornerDetector()
        }
    
    def detect_features(self, image: np.ndarray, detector_name: str = 'sift') -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        """
        Detecta características usando el detector especificado.
        
        Args:
            image: Imagen en escala de grises
            detector_name: Nombre del detector a usar
            
        Returns:
            Tuple con keypoints y descriptores
        """
        if detector_name not in self.detectors:
            raise ValueError(f"Detector '{detector_name}' no disponible. "
                           f"Detectores disponibles: {list(self.detectors.keys())}")
        
        detector = self.detectors[detector_name]
        return detector.detect_and_compute(image)
    
    def compare_detectors(self, image: np.ndarray, 
                         detector_names: List[str] = None) -> Dict[str, Dict[str, Any]]:
        """
        Compara diferentes detectores en la misma imagen.
        
        Args:
            image: Imagen en escala de grises
            detector_names: Lista de detectores a comparar
            
        Returns:
            Diccionario con resultados de cada detector
        """
        if detector_names is None:
            detector_names = list(self.detectors.keys())
        
        results = {}
        
        for name in detector_names:
            if name in self.detectors:
                keypoints, descriptors = self.detect_features(image, name)
                results[name] = {
                    'keypoints': keypoints,
                    'descriptors': descriptors,
                    'num_features': len(keypoints),
                    'descriptor_shape': descriptors.shape if descriptors is not None else None
                }
        
        return results
    
    def visualize_features(self, image: np.ndarray, keypoints: List[cv2.KeyPoint], 
                          title: str = "Características detectadas") -> np.ndarray:
        """
        Visualiza las características detectadas en la imagen.
        
        Args:
            image: Imagen original
            keypoints: Puntos clave detectados
            title: Título para la visualización
            
        Returns:
            Imagen con características dibujadas
        """
        # Crear imagen con características dibujadas
        img_with_keypoints = cv2.drawKeypoints(
            image, keypoints, None, 
            color=(0, 255, 0), 
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )
        
        return img_with_keypoints
    
    def plot_comparison(self, image: np.ndarray, 
                       detector_names: List[str] = None,
                       figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Crea una visualización comparativa de diferentes detectores.
        
        Args:
            image: Imagen en escala de grises
            detector_names: Lista de detectores a comparar
            figsize: Tamaño de la figura
        """
        if detector_names is None:
            detector_names = ['sift', 'orb', 'akaze', 'brisk']
        
        results = self.compare_detectors(image, detector_names)
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.ravel()
        
        for i, (name, result) in enumerate(results.items()):
            if i >= len(axes):
                break
                
            img_with_features = self.visualize_features(
                image, result['keypoints'], 
                f"{name.upper()} - {result['num_features']} características"
            )
            
            axes[i].imshow(img_with_features, cmap='gray')
            axes[i].set_title(f"{name.upper()}\n{result['num_features']} características")
            axes[i].axis('off')
        
        # Ocultar ejes no utilizados
        for i in range(len(results), len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()


def load_and_preprocess_image(image_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Carga y preprocesa una imagen para detección de características.
    
    Args:
        image_path: Ruta a la imagen
        
    Returns:
        Tuple con imagen original en color y en escala de grises
    """
    # Cargar imagen
    img_color = cv2.imread(image_path)
    if img_color is None:
        raise ValueError(f"No se pudo cargar la imagen: {image_path}")
    
    # Convertir de BGR a RGB para matplotlib
    img_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
    
    # Convertir a escala de grises
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_RGB2GRAY)
    
    return img_color, img_gray


if __name__ == "__main__":
    # Ejemplo de uso
    print("Módulo de detección de características")
    print("Detectores disponibles: SIFT, ORB, AKAZE, BRISK, Custom")
    
    # Crear gestor
    manager = FeatureDetectionManager()
    
    # Ejemplo con imagen sintética
    test_image = np.zeros((400, 400), dtype=np.uint8)
    # Agregar algunos elementos para detectar
    cv2.rectangle(test_image, (50, 50), (150, 150), 255, -1)
    cv2.circle(test_image, (300, 300), 50, 128, -1)
    cv2.line(test_image, (0, 200), (400, 200), 200, 5)
    
    print(f"Imagen de prueba creada: {test_image.shape}")
    
    # Detectar características con SIFT
    kp, desc = manager.detect_features(test_image, 'sift')
    print(f"SIFT detectó {len(kp)} características")