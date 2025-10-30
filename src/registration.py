"""
Módulo para registro y fusión de imágenes.

Este módulo implementa técnicas de registro de imágenes incluyendo estimación de homografías,
RANSAC, blending y técnicas de fusión para crear panoramas.

Autores: [Tu nombre]
Fecha: Octubre 2025
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional, Any
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from skimage import measure, morphology
try:
    from skimage.feature import peak_local_maxima
except ImportError:
    # Fallback para versiones más antiguas de scikit-image
    from scipy.ndimage import maximum_filter
    def peak_local_maxima(image, min_distance=1, threshold_abs=None):
        """Implementación alternativa para peak_local_maxima."""
        import numpy as np
        footprint = np.ones((min_distance*2+1, min_distance*2+1))
        local_maxima = maximum_filter(image, footprint=footprint) == image
        if threshold_abs is not None:
            local_maxima &= image > threshold_abs
        coords = np.column_stack(np.where(local_maxima))
        return coords
import warnings


class HomographyEstimator:
    """Estimador de homografías con diferentes métodos."""
    
    def __init__(self, method: str = 'ransac', ransac_threshold: float = 5.0,
                 max_iters: int = 1000, confidence: float = 0.99):
        """
        Inicializa el estimador de homografías.
        
        Args:
            method: Método de estimación ('ransac', 'lmeds', 'rho')
            ransac_threshold: Umbral de distancia para RANSAC
            max_iters: Número máximo de iteraciones
            confidence: Nivel de confianza para RANSAC
        """
        self.method = method
        self.ransac_threshold = ransac_threshold
        self.max_iters = max_iters
        self.confidence = confidence
    
    def estimate_homography(self, pts1: np.ndarray, pts2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estima homografía entre dos conjuntos de puntos.
        
        Args:
            pts1: Puntos en la primera imagen (Nx2)
            pts2: Puntos en la segunda imagen (Nx2)
            
        Returns:
            Tuple con matriz de homografía y máscara de inliers
        """
        if len(pts1) < 4 or len(pts2) < 4:
            return None, None
        
        # Reformatear puntos para OpenCV
        src_pts = pts1.reshape(-1, 1, 2).astype(np.float32)
        dst_pts = pts2.reshape(-1, 1, 2).astype(np.float32)
        
        # Seleccionar método
        if self.method == 'ransac':
            method = cv2.RANSAC
        elif self.method == 'lmeds':
            method = cv2.LMEDS
        elif self.method == 'rho':
            method = cv2.RHO
        else:
            method = cv2.RANSAC
        
        try:
            H, mask = cv2.findHomography(
                src_pts, dst_pts,
                method=method,
                ransacReprojThreshold=self.ransac_threshold,
                maxIters=self.max_iters,
                confidence=self.confidence
            )
            
            return H, mask
        except cv2.error as e:
            print(f"Error en estimación de homografía: {e}")
            return None, None
    
    def evaluate_homography(self, H: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> Dict[str, float]:
        """
        Evalúa la calidad de una homografía.
        
        Args:
            H: Matriz de homografía
            pts1, pts2: Puntos correspondientes
            
        Returns:
            Diccionario con métricas de evaluación
        """
        if H is None:
            return {'rmse': float('inf'), 'mean_error': float('inf'), 'max_error': float('inf')}
        
        # Transformar puntos usando la homografía
        pts1_homo = np.column_stack([pts1, np.ones(len(pts1))])
        pts2_pred_homo = (H @ pts1_homo.T).T
        
        # Convertir de coordenadas homogéneas
        pts2_pred = pts2_pred_homo[:, :2] / pts2_pred_homo[:, 2:]
        
        # Calcular errores
        errors = np.linalg.norm(pts2 - pts2_pred, axis=1)
        
        return {
            'rmse': np.sqrt(np.mean(errors**2)),
            'mean_error': np.mean(errors),
            'std_error': np.std(errors),
            'max_error': np.max(errors),
            'median_error': np.median(errors)
        }


class ImageBlender:
    """Clase para fusión suave de imágenes."""
    
    def __init__(self, blend_method: str = 'linear'):
        """
        Inicializa el blender.
        
        Args:
            blend_method: Método de blending ('linear', 'multiband', 'feather')
        """
        self.blend_method = blend_method
    
    def linear_blend(self, img1: np.ndarray, img2: np.ndarray, 
                    mask1: np.ndarray, mask2: np.ndarray,
                    overlap_mask: np.ndarray) -> np.ndarray:
        """
        Realiza blending lineal en la región de solapamiento.
        
        Args:
            img1, img2: Imágenes a fusionar
            mask1, mask2: Máscaras de las imágenes
            overlap_mask: Máscara de la región de solapamiento
            
        Returns:
            Imagen fusionada
        """
        result = np.zeros_like(img1)
        
        # Regiones sin solapamiento
        result[mask1 & ~overlap_mask] = img1[mask1 & ~overlap_mask]
        result[mask2 & ~overlap_mask] = img2[mask2 & ~overlap_mask]
        
        # Región de solapamiento con blending lineal
        if np.any(overlap_mask):
            # Crear pesos para el blending
            weights1 = np.zeros(overlap_mask.shape, dtype=np.float32)
            weights2 = np.zeros(overlap_mask.shape, dtype=np.float32)
            
            # Usar distancia desde los bordes para calcular pesos
            overlap_coords = np.where(overlap_mask)
            if len(overlap_coords[0]) > 0:
                # Calcular distancias a los bordes de cada imagen
                dist1 = cv2.distanceTransform((mask1 & overlap_mask).astype(np.uint8), 
                                            cv2.DIST_L2, 3)
                dist2 = cv2.distanceTransform((mask2 & overlap_mask).astype(np.uint8), 
                                            cv2.DIST_L2, 3)
                
                # Normalizar pesos
                total_dist = dist1 + dist2
                valid_mask = total_dist > 0
                
                weights1[valid_mask] = dist1[valid_mask] / total_dist[valid_mask]
                weights2[valid_mask] = dist2[valid_mask] / total_dist[valid_mask]
                
                # Aplicar blending
                if len(img1.shape) == 3:
                    for c in range(img1.shape[2]):
                        result[overlap_mask, c] = (weights1[overlap_mask] * img1[overlap_mask, c] + 
                                                 weights2[overlap_mask] * img2[overlap_mask, c])
                else:
                    result[overlap_mask] = (weights1[overlap_mask] * img1[overlap_mask] + 
                                          weights2[overlap_mask] * img2[overlap_mask])
        
        return result
    
    def feather_blend(self, img1: np.ndarray, img2: np.ndarray,
                     mask1: np.ndarray, mask2: np.ndarray,
                     feather_width: int = 20) -> np.ndarray:
        """
        Realiza feather blending.
        
        Args:
            img1, img2: Imágenes a fusionar
            mask1, mask2: Máscaras de las imágenes
            feather_width: Ancho del feathering
            
        Returns:
            Imagen fusionada
        """
        # Crear máscaras de feathering
        dist1 = cv2.distanceTransform(mask1.astype(np.uint8), cv2.DIST_L2, 3)
        dist2 = cv2.distanceTransform(mask2.astype(np.uint8), cv2.DIST_L2, 3)
        
        # Crear pesos con feathering
        weights1 = np.clip(dist1 / feather_width, 0, 1)
        weights2 = np.clip(dist2 / feather_width, 0, 1)
        
        # Normalizar pesos
        total_weights = weights1 + weights2
        valid_mask = total_weights > 0
        
        weights1[valid_mask] /= total_weights[valid_mask]
        weights2[valid_mask] /= total_weights[valid_mask]
        
        # Aplicar blending
        result = np.zeros_like(img1)
        
        if len(img1.shape) == 3:
            for c in range(img1.shape[2]):
                result[:, :, c] = (weights1 * img1[:, :, c] + 
                                 weights2 * img2[:, :, c])
        else:
            result = weights1 * img1 + weights2 * img2
        
        return result.astype(img1.dtype)
    
    def multiband_blend(self, img1: np.ndarray, img2: np.ndarray,
                       mask1: np.ndarray, mask2: np.ndarray,
                       num_bands: int = 5) -> np.ndarray:
        """
        Realiza multiband blending (simplificado).
        
        Args:
            img1, img2: Imágenes a fusionar
            mask1, mask2: Máscaras de las imágenes
            num_bands: Número de bandas de frecuencia
            
        Returns:
            Imagen fusionada
        """
        # Por simplicidad, usar feather blending como aproximación
        return self.feather_blend(img1, img2, mask1, mask2)
    
    def blend_images(self, img1: np.ndarray, img2: np.ndarray,
                    mask1: np.ndarray, mask2: np.ndarray) -> np.ndarray:
        """
        Fusiona dos imágenes usando el método especificado.
        
        Args:
            img1, img2: Imágenes a fusionar
            mask1, mask2: Máscaras de las imágenes
            
        Returns:
            Imagen fusionada
        """
        overlap_mask = mask1 & mask2
        
        if self.blend_method == 'linear':
            return self.linear_blend(img1, img2, mask1, mask2, overlap_mask)
        elif self.blend_method == 'feather':
            return self.feather_blend(img1, img2, mask1, mask2)
        elif self.blend_method == 'multiband':
            return self.multiband_blend(img1, img2, mask1, mask2)
        else:
            # Fallback a linear
            return self.linear_blend(img1, img2, mask1, mask2, overlap_mask)


class ImageRegistrar:
    """Clase principal para registro de imágenes."""
    
    def __init__(self, homography_method: str = 'ransac',
                 blend_method: str = 'linear',
                 ransac_threshold: float = 5.0):
        """
        Inicializa el registrador de imágenes.
        
        Args:
            homography_method: Método para estimación de homografías
            blend_method: Método para blending
            ransac_threshold: Umbral para RANSAC
        """
        self.homography_estimator = HomographyEstimator(
            method=homography_method,
            ransac_threshold=ransac_threshold
        )
        self.blender = ImageBlender(blend_method=blend_method)
        self.homographies = []
        self.reference_image_idx = 0
    
    def register_image_pair(self, img1: np.ndarray, img2: np.ndarray,
                           pts1: np.ndarray, pts2: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Registra un par de imágenes.
        
        Args:
            img1, img2: Imágenes a registrar
            pts1, pts2: Puntos correspondientes
            
        Returns:
            Tuple con imagen registrada y información del registro
        """
        # Estimar homografía
        H, mask = self.homography_estimator.estimate_homography(pts1, pts2)
        
        if H is None:
            return img2, {'success': False, 'error': 'No se pudo estimar homografía'}
        
        # Evaluar homografía
        if mask is not None:
            inlier_pts1 = pts1[mask.ravel() == 1]
            inlier_pts2 = pts2[mask.ravel() == 1]
            evaluation = self.homography_estimator.evaluate_homography(H, inlier_pts1, inlier_pts2)
        else:
            evaluation = self.homography_estimator.evaluate_homography(H, pts1, pts2)
        
        # Transformar imagen
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        
        # Calcular tamaño del canvas
        corners1 = np.array([[0, 0], [w1, 0], [w1, h1], [0, h1]], dtype=np.float32)
        corners2 = np.array([[0, 0], [w2, 0], [w2, h2], [0, h2]], dtype=np.float32)
        
        # Transformar esquinas de img2
        corners2_transformed = cv2.perspectiveTransform(corners2.reshape(-1, 1, 2), H).reshape(-1, 2)
        
        # Encontrar bounding box del resultado
        all_corners = np.vstack([corners1, corners2_transformed])
        x_min, y_min = np.min(all_corners, axis=0)
        x_max, y_max = np.max(all_corners, axis=0)
        
        # Ajustar homografía para el offset
        translation = np.array([[1, 0, -x_min],
                              [0, 1, -y_min],
                              [0, 0, 1]], dtype=np.float32)
        
        H_adjusted = translation @ H
        translation_img1 = translation.copy()
        
        # Crear canvas
        canvas_width = int(np.ceil(x_max - x_min))
        canvas_height = int(np.ceil(y_max - y_min))
        
        # Warpar imágenes
        img1_warped = cv2.warpPerspective(img1, translation_img1, (canvas_width, canvas_height))
        img2_warped = cv2.warpPerspective(img2, H_adjusted, (canvas_width, canvas_height))
        
        # Crear máscaras
        mask1 = cv2.warpPerspective(np.ones((h1, w1), dtype=np.uint8) * 255, 
                                   translation_img1, (canvas_width, canvas_height))
        mask2 = cv2.warpPerspective(np.ones((h2, w2), dtype=np.uint8) * 255, 
                                   H_adjusted, (canvas_width, canvas_height))
        
        mask1 = mask1 > 0
        mask2 = mask2 > 0
        
        # Fusionar imágenes
        result = self.blender.blend_images(img1_warped, img2_warped, mask1, mask2)
        
        # Información del registro
        info = {
            'success': True,
            'homography': H,
            'homography_adjusted': H_adjusted,
            'evaluation': evaluation,
            'inliers': np.sum(mask) if mask is not None else len(pts1),
            'total_matches': len(pts1),
            'inlier_ratio': np.sum(mask) / len(pts1) if mask is not None else 1.0,
            'canvas_size': (canvas_width, canvas_height),
            'offset': (x_min, y_min)
        }
        
        return result, info
    
    def register_multiple_images(self, images: List[np.ndarray],
                               keypoints_list: List[List],
                               descriptors_list: List[np.ndarray],
                               reference_idx: int = 0) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Registra múltiples imágenes usando una imagen de referencia.
        
        Args:
            images: Lista de imágenes
            keypoints_list: Lista de keypoints para cada imagen
            descriptors_list: Lista de descriptores para cada imagen
            reference_idx: Índice de la imagen de referencia
            
        Returns:
            Tuple con imagen fusionada e información de cada registro
        """
        if not images:
            return None, []
        
        if reference_idx >= len(images):
            reference_idx = 0
        
        self.reference_image_idx = reference_idx
        reference_img = images[reference_idx]
        reference_kp = keypoints_list[reference_idx]
        reference_desc = descriptors_list[reference_idx]
        
        # Inicializar con imagen de referencia
        result = reference_img.copy()
        registration_info = []
        
        # Registrar cada imagen con la referencia
        for i, (img, kp, desc) in enumerate(zip(images, keypoints_list, descriptors_list)):
            if i == reference_idx:
                info = {
                    'image_idx': i,
                    'is_reference': True,
                    'success': True
                }
                registration_info.append(info)
                continue
            
            # Emparejar características con la imagen de referencia
            from .matching import MatchingManager
            matcher = MatchingManager()
            matches = matcher.match_descriptors(reference_desc, desc, 'bf')
            
            if len(matches) < 10:
                info = {
                    'image_idx': i,
                    'is_reference': False,
                    'success': False,
                    'error': f'Pocos matches encontrados: {len(matches)}'
                }
                registration_info.append(info)
                continue
            
            # Obtener puntos correspondientes
            pts_ref, pts_img = matcher.get_matched_points(matches, reference_kp, kp)
            
            # Registrar imagen
            registered_img, reg_info = self.register_image_pair(result, img, pts_ref, pts_img)
            
            if reg_info['success']:
                result = registered_img
                reg_info['image_idx'] = i
                reg_info['is_reference'] = False
                reg_info['matches_count'] = len(matches)
            
            registration_info.append(reg_info)
        
        return result, registration_info
    
    def create_panorama_sequential(self, images: List[np.ndarray],
                                 keypoints_list: List[List],
                                 descriptors_list: List[np.ndarray]) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Crea un panorama registrando imágenes secuencialmente.
        
        Args:
            images: Lista de imágenes ordenadas secuencialmente
            keypoints_list: Lista de keypoints
            descriptors_list: Lista de descriptores
            
        Returns:
            Tuple con panorama y información de registro
        """
        if len(images) < 2:
            return images[0] if images else None, []
        
        from .matching import MatchingManager
        matcher = MatchingManager()
        
        result = images[0].copy()
        registration_info = []
        
        # Información de la primera imagen
        info = {
            'image_idx': 0,
            'is_first': True,
            'success': True
        }
        registration_info.append(info)
        
        current_kp = keypoints_list[0]
        current_desc = descriptors_list[0]
        
        # Registrar cada imagen consecutiva
        for i in range(1, len(images)):
            img = images[i]
            kp = keypoints_list[i]
            desc = descriptors_list[i]
            
            # Emparejar con el resultado actual
            matches = matcher.match_descriptors(current_desc, desc, 'bf')
            
            if len(matches) < 10:
                info = {
                    'image_idx': i,
                    'success': False,
                    'error': f'Pocos matches encontrados: {len(matches)}'
                }
                registration_info.append(info)
                continue
            
            # Obtener puntos correspondientes
            pts_current, pts_img = matcher.get_matched_points(matches, current_kp, kp)
            
            # Registrar imagen
            registered_img, reg_info = self.register_image_pair(result, img, pts_current, pts_img)
            
            if reg_info['success']:
                result = registered_img
                reg_info['image_idx'] = i
                reg_info['matches_count'] = len(matches)
                
                # Actualizar keypoints para la siguiente iteración
                # (Esto es simplificado; en una implementación completa,
                # se actualizarían los keypoints del resultado fusionado)
                current_kp = kp
                current_desc = desc
            
            registration_info.append(reg_info)
        
        return result, registration_info


def compute_image_overlap(img1: np.ndarray, img2: np.ndarray, 
                         H: np.ndarray) -> float:
    """
    Calcula el porcentaje de solapamiento entre dos imágenes dada una homografía.
    
    Args:
        img1, img2: Imágenes
        H: Homografía de img1 a img2
        
    Returns:
        Porcentaje de solapamiento (0-1)
    """
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    # Esquinas de img1
    corners1 = np.array([[0, 0], [w1, 0], [w1, h1], [0, h1]], dtype=np.float32)
    
    # Transformar esquinas usando homografía
    corners1_transformed = cv2.perspectiveTransform(corners1.reshape(-1, 1, 2), H).reshape(-1, 2)
    
    # Crear máscaras
    mask1_in_img2 = np.zeros((h2, w2), dtype=np.uint8)
    cv2.fillPoly(mask1_in_img2, [corners1_transformed.astype(np.int32)], 255)
    
    # Calcular área de solapamiento
    overlap_area = np.sum(mask1_in_img2 > 0)
    img2_area = h2 * w2
    
    overlap_ratio = overlap_area / img2_area
    
    return min(overlap_ratio, 1.0)


def bundle_adjustment_simple(images: List[np.ndarray], 
                           homographies: List[np.ndarray],
                           points_2d: List[np.ndarray]) -> List[np.ndarray]:
    """
    Realiza bundle adjustment simplificado para refinar homografías.
    
    Args:
        images: Lista de imágenes
        homographies: Lista de homografías iniciales
        points_2d: Lista de puntos 2D correspondientes
        
    Returns:
        Lista de homografías refinadas
    """
    # Implementación simplificada - en una versión completa,
    # se usaría optimización no lineal para refinar todas las homografías
    # simultáneamente considerando todas las correspondencias
    
    return homographies  # Por ahora, retornar las homografías originales


if __name__ == "__main__":
    # Ejemplo de uso
    print("Módulo de registro de imágenes")
    print("Funcionalidades: Estimación de homografías, RANSAC, Blending, Panoramas")
    
    # Crear registrador
    registrar = ImageRegistrar()
    
    # Crear imágenes de prueba
    img1 = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    img2 = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    
    # Puntos correspondientes de prueba
    pts1 = np.random.rand(20, 2) * 200 + 50
    pts2 = pts1 + np.random.randn(20, 2) * 2  # Pequeña perturbación
    
    print(f"Registrando imágenes con {len(pts1)} puntos correspondientes...")
    
    # Registrar imágenes
    result, info = registrar.register_image_pair(img1, img2, pts1, pts2)
    
    if info['success']:
        print(f"Registro exitoso:")
        print(f"  - RMSE: {info['evaluation']['rmse']:.2f}")
        print(f"  - Inliers: {info['inliers']}/{info['total_matches']}")
        print(f"  - Canvas: {info['canvas_size']}")
    else:
        print(f"Error en registro: {info.get('error', 'Desconocido')}")