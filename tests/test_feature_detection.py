"""
Pruebas unitarias para el módulo de detección de características.

Este archivo contiene pruebas básicas para validar el funcionamiento
de los detectores de características implementados.

Autores: [Tu nombre]
Fecha: Octubre 2025
"""

import unittest
import numpy as np
import cv2
import sys
from pathlib import Path

# Añadir src al path
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
sys.path.append(str(src_path))

try:
    from feature_detection import (
        SIFTDetector, ORBDetector, AKAZEDetector, 
        BRISKDetector, FeatureDetectionManager
    )
    from utils import validate_image, validate_keypoints, validate_descriptors
    MODULES_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import modules: {e}")
    MODULES_AVAILABLE = False


class TestFeatureDetection(unittest.TestCase):
    """Pruebas para detectores de características."""
    
    def setUp(self):
        """Configuración inicial para las pruebas."""
        # Crear imagen de prueba
        self.test_image = np.zeros((300, 400), dtype=np.uint8)
        
        # Añadir algunos elementos detectables
        cv2.rectangle(self.test_image, (50, 50), (150, 150), 255, -1)
        cv2.circle(self.test_image, (300, 200), 50, 128, -1)
        cv2.line(self.test_image, (0, 200), (400, 200), 200, 5)
        
        # Añadir ruido para hacer más realista
        noise = np.random.normal(0, 10, self.test_image.shape).astype(np.uint8)
        self.test_image = cv2.add(self.test_image, noise)
    
    @unittest.skipUnless(MODULES_AVAILABLE, "Modules not available")
    def test_sift_detector(self):
        """Prueba el detector SIFT."""
        detector = SIFTDetector()
        keypoints, descriptors = detector.detect_and_compute(self.test_image)
        
        self.assertIsInstance(keypoints, list)
        self.assertTrue(len(keypoints) > 0, "SIFT should detect some keypoints")
        self.assertIsNotNone(descriptors)
        self.assertEqual(len(keypoints), len(descriptors))
        
        # Verificar que los descriptores tienen la dimensión correcta (128 para SIFT)
        if len(descriptors) > 0:
            self.assertEqual(descriptors.shape[1], 128)
    
    @unittest.skipUnless(MODULES_AVAILABLE, "Modules not available")
    def test_orb_detector(self):
        """Prueba el detector ORB."""
        detector = ORBDetector()
        keypoints, descriptors = detector.detect_and_compute(self.test_image)
        
        self.assertIsInstance(keypoints, list)
        if len(keypoints) > 0:
            self.assertIsNotNone(descriptors)
            self.assertEqual(len(keypoints), len(descriptors))
            # ORB usa descriptores binarios de 32 bytes (256 bits)
            self.assertEqual(descriptors.shape[1], 32)
    
    @unittest.skipUnless(MODULES_AVAILABLE, "Modules not available")
    def test_akaze_detector(self):
        """Prueba el detector AKAZE."""
        detector = AKAZEDetector()
        keypoints, descriptors = detector.detect_and_compute(self.test_image)
        
        self.assertIsInstance(keypoints, list)
        # AKAZE puede no encontrar características en imágenes muy simples
        if len(keypoints) > 0:
            self.assertIsNotNone(descriptors)
            self.assertEqual(len(keypoints), len(descriptors))
    
    @unittest.skipUnless(MODULES_AVAILABLE, "Modules not available")
    def test_feature_detection_manager(self):
        """Prueba el gestor de detección de características."""
        manager = FeatureDetectionManager()
        
        # Probar diferentes detectores
        for detector_name in ['sift', 'orb', 'akaze']:
            with self.subTest(detector=detector_name):
                keypoints, descriptors = manager.detect_features(
                    self.test_image, detector_name
                )
                
                self.assertIsInstance(keypoints, list)
                # Permitir que algunos detectores no encuentren características
                if len(keypoints) > 0:
                    self.assertIsNotNone(descriptors)
    
    def test_invalid_detector(self):
        """Prueba manejo de detector inválido."""
        if MODULES_AVAILABLE:
            manager = FeatureDetectionManager()
            
            with self.assertRaises(ValueError):
                manager.detect_features(self.test_image, 'invalid_detector')


class TestUtils(unittest.TestCase):
    """Pruebas para funciones de utilidades."""
    
    def test_validate_image(self):
        """Prueba validación de imágenes."""
        # Imagen válida
        valid_image = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertTrue(validate_image(valid_image))
        
        # Imagen en escala de grises válida
        valid_gray = np.zeros((100, 100), dtype=np.uint8)
        self.assertTrue(validate_image(valid_gray))
        
        # Casos inválidos
        self.assertFalse(validate_image(None))
        self.assertFalse(validate_image([]))
        self.assertFalse(validate_image(np.array([])))
    
    def test_validate_keypoints(self):
        """Prueba validación de keypoints."""
        # Crear keypoints válidos
        valid_kp = [cv2.KeyPoint(10, 20, 5), cv2.KeyPoint(30, 40, 8)]
        self.assertTrue(validate_keypoints(valid_kp))
        
        # Casos inválidos
        self.assertFalse(validate_keypoints([]))
        self.assertFalse(validate_keypoints(None))
        self.assertFalse(validate_keypoints(['invalid']))
    
    def test_validate_descriptors(self):
        """Prueba validación de descriptores."""
        # Descriptores válidos
        valid_desc = np.random.rand(10, 128).astype(np.float32)
        self.assertTrue(validate_descriptors(valid_desc))
        
        # Casos inválidos
        self.assertFalse(validate_descriptors(None))
        self.assertFalse(validate_descriptors(np.array([])))
        self.assertFalse(validate_descriptors(np.random.rand(10)))  # 1D array


class TestImageProcessing(unittest.TestCase):
    """Pruebas para procesamiento de imágenes."""
    
    def test_image_creation(self):
        """Prueba creación de imágenes de prueba."""
        # Crear imagen RGB
        img_rgb = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        self.assertEqual(img_rgb.shape, (200, 300, 3))
        self.assertEqual(img_rgb.dtype, np.uint8)
        
        # Crear imagen en escala de grises
        img_gray = np.random.randint(0, 255, (200, 300), dtype=np.uint8)
        self.assertEqual(img_gray.shape, (200, 300))
        self.assertEqual(img_gray.dtype, np.uint8)
    
    def test_image_conversion(self):
        """Prueba conversión entre espacios de color."""
        # Crear imagen RGB
        img_rgb = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # Convertir a escala de grises
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        
        self.assertEqual(img_gray.shape, (100, 100))
        self.assertEqual(img_gray.dtype, np.uint8)


class TestConfiguration(unittest.TestCase):
    """Pruebas para configuración."""
    
    def test_config_file_exists(self):
        """Verifica que el archivo de configuración existe."""
        config_file = project_root / "config.json"
        self.assertTrue(config_file.exists(), 
                       "Config file should exist in project root")
    
    def test_requirements_file_exists(self):
        """Verifica que el archivo de requirements existe."""
        req_file = project_root / "requirements.txt"
        self.assertTrue(req_file.exists(), 
                       "Requirements file should exist in project root")


def run_basic_tests():
    """Ejecuta pruebas básicas sin dependencias externas."""
    print("🧪 Ejecutando pruebas básicas...")
    
    # Pruebas de NumPy
    test_array = np.array([1, 2, 3, 4, 5])
    assert len(test_array) == 5, "NumPy array test failed"
    print("OK: NumPy funcionando correctamente")
    
    # Pruebas de OpenCV básicas
    try:
        test_img = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(test_img, (10, 10), (50, 50), 255, -1)
        assert np.max(test_img) == 255, "OpenCV drawing test failed"
        print("OK: OpenCV funcionando correctamente")
    except Exception as e:
        print(f"ERROR: Error en OpenCV: {e}")
    
    # Verificar estructura de archivos
    expected_files = [
        "README.md",
        "requirements.txt", 
        "config.json"
    ]
    
    for file in expected_files:
        file_path = project_root / file
        if file_path.exists():
            print(f"OK: {file} encontrado")
        else:
            print(f"FALTA: {file} no encontrado")
    
    print("Pruebas básicas completadas")


if __name__ == '__main__':
    print("SISTEMA DE PRUEBAS - REGISTRO DE IMÁGENES")
    print("=" * 50)
    
    # Ejecutar pruebas básicas primero
    run_basic_tests()
    
    print("\n" + "=" * 50)
    print("Ejecutando pruebas unitarias...")
    
    if MODULES_AVAILABLE:
        # Ejecutar suite completa de pruebas
        unittest.main(argv=[''], exit=False, verbosity=2)
    else:
        print("AVISO: Módulos no disponibles. Ejecutar 'pip install -r requirements.txt' primero.")
        print("Solo se ejecutaron las pruebas básicas.")
    
    print("\nPruebas completadas")