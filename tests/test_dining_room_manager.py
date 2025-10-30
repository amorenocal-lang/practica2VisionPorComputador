"""
Test específico para el gestor de imágenes del comedor
"""

import unittest
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from dining_room_manager import DiningRoomImageManager

class TestDiningRoomManager(unittest.TestCase):
    """Tests para el gestor de imágenes del comedor."""
    
    def setUp(self):
        """Configuración para cada test."""
        self.manager = DiningRoomImageManager()
    
    def test_manager_initialization(self):
        """Prueba la inicialización del gestor."""
        self.assertIsInstance(self.manager, DiningRoomImageManager)
        self.assertGreater(len(self.manager), 0)
    
    def test_images_loaded(self):
        """Prueba que las imágenes se carguen correctamente."""
        images = self.manager.get_all_images('rgb')
        self.assertGreater(len(images), 0)
        self.assertLessEqual(len(images), 3, "No deberían cargarse más de 3 imágenes")
        
        # Verificar que las imágenes esperadas están presentes
        expected_names = ['IMG01', 'IMG02', 'IMG03']
        for name in expected_names[:len(images)]:
            self.assertIn(name, images)
    
    def test_image_formats(self):
        """Prueba que las imágenes estén disponibles en diferentes formatos."""
        image_names = list(self.manager.images.keys())
        if not image_names:
            self.skipTest("No hay imágenes cargadas")
        
        first_image = image_names[0]
        
        # Probar diferentes formatos
        rgb_img = self.manager.get_image(first_image, 'rgb')
        gray_img = self.manager.get_image(first_image, 'gray')
        bgr_img = self.manager.get_image(first_image, 'bgr')
        
        # Verificar que son arrays de numpy
        self.assertIsInstance(rgb_img, np.ndarray)
        self.assertIsInstance(gray_img, np.ndarray)
        self.assertIsInstance(bgr_img, np.ndarray)
        
        # Verificar dimensiones
        self.assertEqual(len(rgb_img.shape), 3)  # RGB debe tener 3 canales
        self.assertEqual(len(gray_img.shape), 2)  # Gray debe tener 2 dimensiones
        self.assertEqual(len(bgr_img.shape), 3)  # BGR debe tener 3 canales
        
        # Verificar que las dimensiones espaciales coinciden
        self.assertEqual(rgb_img.shape[:2], gray_img.shape)
        self.assertEqual(rgb_img.shape[:2], bgr_img.shape[:2])
    
    def test_image_validation(self):
        """Prueba la validación de imágenes."""
        validation_results = self.manager.validate_images()
        
        # Verificar que todas las imágenes pasan la validación
        for name, is_valid in validation_results.items():
            self.assertTrue(is_valid, f"La imagen {name} no pasó la validación")
    
    def test_image_info(self):
        """Prueba la obtención de información de imágenes."""
        info = self.manager.get_image_info()
        
        for name, img_info in info.items():
            # Verificar que la información contiene los campos esperados
            required_fields = ['shape', 'size_mb', 'path', 'channels']
            for field in required_fields:
                self.assertIn(field, img_info)
            
            # Verificar tipos de datos
            self.assertIsInstance(img_info['shape'], tuple)
            self.assertIsInstance(img_info['size_mb'], (int, float))
            self.assertIsInstance(img_info['path'], str)
            self.assertIsInstance(img_info['channels'], int)
            
            # Verificar valores lógicos
            self.assertEqual(img_info['channels'], 3)  # Imágenes RGB
            self.assertGreater(img_info['size_mb'], 0)
    
    def test_image_pairs(self):
        """Prueba la generación de pares de imágenes."""
        pairs = self.manager.get_image_pairs()
        
        n_images = len(self.manager)
        expected_pairs = n_images * (n_images - 1) // 2
        
        self.assertEqual(len(pairs), expected_pairs)
        
        # Verificar que no hay pares duplicados
        unique_pairs = set(pairs)
        self.assertEqual(len(unique_pairs), len(pairs))
        
        # Verificar que cada par contiene nombres válidos
        valid_names = set(self.manager.images.keys())
        for pair in pairs:
            self.assertIn(pair[0], valid_names)
            self.assertIn(pair[1], valid_names)
            self.assertNotEqual(pair[0], pair[1])
    
    def test_reference_objects(self):
        """Prueba la obtención de objetos de referencia."""
        ref_objects = self.manager.get_reference_objects()
        
        # Verificar que hay objetos de referencia
        self.assertGreater(len(ref_objects), 0)
        
        # Verificar objetos esperados
        expected_objects = ['cuadro_virgen', 'mesa']
        for obj_name in expected_objects:
            if obj_name in ref_objects:
                obj_info = ref_objects[obj_name]
                # Verificar que tiene las dimensiones necesarias
                self.assertIn('name', obj_info)
                # Al menos una dimensión debe estar presente
                has_dimension = any(key in obj_info for key in ['height_cm', 'width_cm', 'length_cm'])
                self.assertTrue(has_dimension, f"Objeto {obj_name} debe tener dimensiones")

def run_dining_room_tests():
    """Ejecuta todos los tests del gestor de imágenes del comedor."""
    print("=" * 60)
    print("TESTS DEL GESTOR DE IMÁGENES DEL COMEDOR")
    print("=" * 60)
    
    # Verificar que las imágenes existen
    data_dir = "data/original"
    if not os.path.exists(data_dir):
        print(f"❌ ERROR: Directorio {data_dir} no encontrado")
        return False
    
    image_files = [f for f in os.listdir(data_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not image_files:
        print(f"❌ ERROR: No se encontraron imágenes en {data_dir}")
        return False
    
    print(f"✅ Encontradas {len(image_files)} imágenes: {image_files}")
    
    # Ejecutar tests
    suite = unittest.TestLoader().loadTestsFromTestCase(TestDiningRoomManager)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Resumen
    print("\n" + "=" * 60)
    if result.wasSuccessful():
        print("✅ TODOS LOS TESTS PASARON CORRECTAMENTE")
        return True
    else:
        print("❌ ALGUNOS TESTS FALLARON")
        print(f"Fallos: {len(result.failures)}")
        print(f"Errores: {len(result.errors)}")
        return False

if __name__ == "__main__":
    success = run_dining_room_tests()
    if success:
        print("\n🎉 El gestor de imágenes del comedor está listo para usar!")
    else:
        print("\n⚠️  Hay problemas que necesitan resolverse.")