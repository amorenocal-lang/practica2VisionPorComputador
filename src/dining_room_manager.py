"""
Gestor de Imágenes del Comedor
Módulo especializado para el manejo de las 3 imágenes del comedor
"""

import os
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
from pathlib import Path
import logging

class DiningRoomImageManager:
    """Gestor especializado para las imágenes del comedor."""
    
    def __init__(self, data_dir: str = "data/original", config_path: str = "config.json"):
        """
        Inicializa el gestor de imágenes del comedor.
        
        Args:
            data_dir: Directorio con las imágenes originales
            config_path: Ruta al archivo de configuración
        """
        self.data_dir = Path(data_dir)
        self.config_path = Path(config_path)
        self.images = {}
        self.config = self._load_config()
        
        # Configurar logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Cargar imágenes automáticamente
        self._load_images()
    
    def _load_config(self) -> dict:
        """Carga la configuración desde el archivo JSON."""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            self.logger.warning(f"Archivo de configuración no encontrado: {self.config_path}")
            return self._default_config()
    
    def _default_config(self) -> dict:
        """Configuración por defecto."""
        return {
            "performance": {
                "max_image_size": [2048, 2048],
                "resize_large_images": True
            },
            "measurement": {
                "reference_objects": {
                    "cuadro_virgen": {
                        "name": "Cuadro de la Virgen de Guadalupe",
                        "height_cm": 117.0,
                        "width_cm": 20.0
                    },
                    "mesa": {
                        "name": "Mesa del comedor",
                        "width_cm": 161.1,
                        "height_cm": 80.0
                    }
                }
            }
        }
    
    def _load_images(self) -> None:
        """Carga todas las imágenes del comedor."""
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Directorio de datos no encontrado: {self.data_dir}")
        
        # Buscar imágenes con patrones comunes
        image_patterns = ["IMG01.jpg", "IMG02.jpg", "IMG03.jpg", "*.jpg", "*.jpeg", "*.png"]
        found_images = []
        
        for pattern in image_patterns:
            if pattern.startswith("IMG"):
                # Buscar archivos específicos
                image_path = self.data_dir / pattern
                if image_path.exists():
                    found_images.append(image_path)
            else:
                # Buscar por patrón
                found_images.extend(self.data_dir.glob(pattern))
        
        # Eliminar duplicados y ordenar
        found_images = sorted(list(set(found_images)))
        
        if not found_images:
            raise FileNotFoundError(f"No se encontraron imágenes en {self.data_dir}")
        
        self.logger.info(f"Encontradas {len(found_images)} imágenes")
        
        # Cargar las primeras 3 imágenes (o todas si hay menos de 3)
        for i, image_path in enumerate(found_images[:3]):
            image_name = f"IMG{i+1:02d}"
            self.images[image_name] = self._load_single_image(image_path)
            self.logger.info(f"Cargada imagen {image_name}: {image_path.name}")
    
    def _load_single_image(self, image_path: Path) -> dict:
        """
        Carga una imagen individual con metadatos.
        
        Args:
            image_path: Ruta a la imagen
            
        Returns:
            Diccionario con la imagen y metadatos
        """
        # Cargar imagen en color
        image_color = cv2.imread(str(image_path))
        if image_color is None:
            raise ValueError(f"No se pudo cargar la imagen: {image_path}")
        
        # Convertir de BGR a RGB para matplotlib
        image_rgb = cv2.cvtColor(image_color, cv2.COLOR_BGR2RGB)
        
        # Crear versión en escala de grises
        image_gray = cv2.cvtColor(image_color, cv2.COLOR_BGR2GRAY)
        
        # Redimensionar si es necesario
        max_size = self.config.get("performance", {}).get("max_image_size", [2048, 2048])
        if self.config.get("performance", {}).get("resize_large_images", True):
            if image_rgb.shape[0] > max_size[0] or image_rgb.shape[1] > max_size[1]:
                scale = min(max_size[0] / image_rgb.shape[0], max_size[1] / image_rgb.shape[1])
                new_size = (int(image_rgb.shape[1] * scale), int(image_rgb.shape[0] * scale))
                
                image_rgb = cv2.resize(image_rgb, new_size, interpolation=cv2.INTER_LANCZOS4)
                image_gray = cv2.resize(image_gray, new_size, interpolation=cv2.INTER_LANCZOS4)
                self.logger.info(f"Imagen redimensionada a {new_size}")
        
        return {
            'rgb': image_rgb,
            'original': image_rgb,
            'gray': image_gray,
            'bgr': cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
            'path': str(image_path),
            'shape': image_rgb.shape,
            'size_mb': image_path.stat().st_size / (1024 * 1024)
        }
    
    def get_image(self, image_name: str, format: str = 'rgb') -> np.ndarray:
        """
        Obtiene una imagen en el formato especificado.
        
        Args:
            image_name: Nombre de la imagen (IMG01, IMG02, IMG03)
            format: Formato deseado ('rgb', 'gray', 'bgr')
            
        Returns:
            Array de la imagen
        """
        if image_name not in self.images:
            available = list(self.images.keys())
            raise KeyError(f"Imagen '{image_name}' no encontrada. Disponibles: {available}")
        
        if format not in ['rgb', 'gray', 'bgr', 'original']:
            raise ValueError(f"Formato '{format}' no válido. Use: rgb, gray, bgr, original")
        
        if format == 'original':
            format = 'rgb'
        
        return self.images[image_name][format]
    
    def get_all_images(self, format: str = 'rgb') -> Dict[str, np.ndarray]:
        """
        Obtiene todas las imágenes en el formato especificado.
        
        Args:
            format: Formato deseado ('rgb', 'gray', 'bgr')
            
        Returns:
            Diccionario con todas las imágenes
        """
        return {name: self.get_image(name, format) for name in self.images.keys()}
    
    def get_image_info(self) -> Dict[str, dict]:
        """
        Obtiene información de todas las imágenes cargadas.
        
        Returns:
            Diccionario con información de cada imagen
        """
        info = {}
        for name, img_data in self.images.items():
            info[name] = {
                'shape': img_data['shape'],
                'size_mb': round(img_data['size_mb'], 2),
                'path': img_data['path'],
                'channels': 3 if len(img_data['shape']) == 3 else 1
            }
        return info
    
    def get_reference_objects(self) -> Dict[str, dict]:
        """
        Obtiene los objetos de referencia para mediciones.
        
        Returns:
            Diccionario con objetos de referencia
        """
        return self.config.get("measurement", {}).get("reference_objects", {})
    
    def validate_images(self) -> Dict[str, bool]:
        """
        Valida que todas las imágenes estén correctamente cargadas.
        
        Returns:
            Diccionario con el estado de validación de cada imagen
        """
        validation_results = {}
        
        for name, img_data in self.images.items():
            try:
                # Verificar que todas las versiones existan
                required_formats = ['original', 'gray', 'bgr']
                all_formats_valid = all(
                    fmt in img_data and isinstance(img_data[fmt], np.ndarray) 
                    for fmt in required_formats
                )
                
                # Verificar dimensiones consistentes
                shapes_consistent = (
                    img_data['original'].shape[:2] == img_data['gray'].shape and
                    img_data['original'].shape == img_data['bgr'].shape
                )
                
                # Verificar que no estén vacías
                not_empty = all(
                    img_data[fmt].size > 0 for fmt in required_formats
                )
                
                validation_results[name] = all_formats_valid and shapes_consistent and not_empty
                
            except Exception as e:
                self.logger.error(f"Error validando imagen {name}: {e}")
                validation_results[name] = False
        
        return validation_results
    
    def get_image_pairs(self) -> List[Tuple[str, str]]:
        """
        Genera todas las combinaciones posibles de pares de imágenes.
        
        Returns:
            Lista de tuplas con nombres de pares de imágenes
        """
        image_names = list(self.images.keys())
        pairs = []
        
        for i in range(len(image_names)):
            for j in range(i + 1, len(image_names)):
                pairs.append((image_names[i], image_names[j]))
        
        return pairs
    
    def create_image_mosaic(self, save_path: Optional[str] = None) -> np.ndarray:
        """
        Crea un mosaico con todas las imágenes cargadas.
        
        Args:
            save_path: Ruta opcional para guardar el mosaico
            
        Returns:
            Array del mosaico creado
        """
        import matplotlib.pyplot as plt
        
        images = self.get_all_images('rgb')
        n_images = len(images)
        
        if n_images == 0:
            raise ValueError("No hay imágenes cargadas")
        
        # Configurar el layout del mosaico
        if n_images <= 3:
            rows, cols = 1, n_images
        else:
            rows = int(np.ceil(np.sqrt(n_images)))
            cols = int(np.ceil(n_images / rows))
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 10))
        if n_images == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes
        else:
            axes = axes.flatten()
        
        for i, (name, image) in enumerate(images.items()):
            axes[i].imshow(image)
            axes[i].set_title(f'{name} - {image.shape[1]}x{image.shape[0]}')
            axes[i].axis('off')
        
        # Ocultar ejes vacíos
        for i in range(n_images, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Mosaico guardado en: {save_path}")
        
        # Convertir a array
        fig.canvas.draw()
        mosaic_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        mosaic_array = mosaic_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        plt.close(fig)
        return mosaic_array
    
    def __len__(self) -> int:
        """Retorna el número de imágenes cargadas."""
        return len(self.images)
    
    def __str__(self) -> str:
        """Representación en string del gestor."""
        return f"DiningRoomImageManager({len(self.images)} imágenes cargadas)"
    
    def __repr__(self) -> str:
        """Representación detallada del gestor."""
        image_info = ", ".join([f"{name}: {data['shape']}" for name, data in self.images.items()])
        return f"DiningRoomImageManager([{image_info}])"