"""
Módulo para emparejamiento robusto de características.

Este módulo implementa diferentes estrategias de matching y filtrado de outliers
para el proyecto de registro de imágenes.

Autores: [Tu nombre]
Fecha: Octubre 2025
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors


class FeatureMatcher:
    """Clase base para emparejamiento de características."""
    
    def __init__(self, distance_threshold: float = 0.7):
        """
        Inicializa el matcher.
        
        Args:
            distance_threshold: Umbral para filtrar matches por distancia
        """
        self.distance_threshold = distance_threshold
    
    def match_features(self, desc1: np.ndarray, desc2: np.ndarray) -> List[cv2.DMatch]:
        """
        Método abstracto para emparejar características.
        
        Args:
            desc1: Descriptores de la primera imagen
            desc2: Descriptores de la segunda imagen
            
        Returns:
            Lista de matches
        """
        raise NotImplementedError


class BFMatcher(FeatureMatcher):
    """Matcher de fuerza bruta (Brute Force)."""
    
    def __init__(self, norm_type=cv2.NORM_L2, cross_check: bool = True, 
                 distance_threshold: float = 0.7):
        """
        Inicializa el BF Matcher.
        
        Args:
            norm_type: Tipo de norma para calcular distancias
            cross_check: Si activar cross-checking
            distance_threshold: Umbral para filtrar matches
        """
        super().__init__(distance_threshold)
        self.matcher = cv2.BFMatcher(norm_type, cross_check)
        self.cross_check = cross_check
    
    def match_features(self, desc1: np.ndarray, desc2: np.ndarray) -> List[cv2.DMatch]:
        """Empareja características usando BF Matcher."""
        if desc1 is None or desc2 is None:
            return []
        
        if self.cross_check:
            matches = self.matcher.match(desc1, desc2)
            # Ordenar por distancia
            matches = sorted(matches, key=lambda x: x.distance)
        else:
            # Usar knnMatch para obtener los 2 mejores matches
            knn_matches = self.matcher.knnMatch(desc1, desc2, k=2)
            matches = self._apply_ratio_test(knn_matches)
        
        return matches
    
    def _apply_ratio_test(self, knn_matches: List[List[cv2.DMatch]]) -> List[cv2.DMatch]:
        """Aplica el test de ratio de Lowe."""
        good_matches = []
        for match_pair in knn_matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.distance_threshold * n.distance:
                    good_matches.append(m)
        return good_matches


class FLANNMatcher(FeatureMatcher):
    """Matcher FLANN (Fast Library for Approximate Nearest Neighbors)."""
    
    def __init__(self, distance_threshold: float = 0.7, algorithm: str = 'kdtree'):
        """
        Inicializa el FLANN Matcher.
        
        Args:
            distance_threshold: Umbral para el test de ratio
            algorithm: Algoritmo FLANN ('kdtree' para SIFT/SURF, 'lsh' para ORB)
        """
        super().__init__(distance_threshold)
        
        if algorithm == 'kdtree':
            # Parámetros para algoritmos como SIFT y SURF
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        else:  # LSH para descriptores binarios como ORB
            FLANN_INDEX_LSH = 6
            index_params = dict(algorithm=FLANN_INDEX_LSH,
                              table_number=6,
                              key_size=12,
                              multi_probe_level=1)
        
        search_params = dict(checks=50)
        self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
    
    def match_features(self, desc1: np.ndarray, desc2: np.ndarray) -> List[cv2.DMatch]:
        """Empareja características usando FLANN Matcher."""
        if desc1 is None or desc2 is None:
            return []
        
        # Asegurar que los descriptores tengan el tipo correcto
        if desc1.dtype != np.float32:
            desc1 = desc1.astype(np.float32)
        if desc2.dtype != np.float32:
            desc2 = desc2.astype(np.float32)
        
        try:
            knn_matches = self.matcher.knnMatch(desc1, desc2, k=2)
            good_matches = self._apply_ratio_test(knn_matches)
            return good_matches
        except cv2.error:
            # Fallback al BF matcher si FLANN falla
            bf = cv2.BFMatcher()
            knn_matches = bf.knnMatch(desc1, desc2, k=2)
            return self._apply_ratio_test(knn_matches)
    
    def _apply_ratio_test(self, knn_matches: List[List[cv2.DMatch]]) -> List[cv2.DMatch]:
        """Aplica el test de ratio de Lowe."""
        good_matches = []
        for match_pair in knn_matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.distance_threshold * n.distance:
                    good_matches.append(m)
        return good_matches


class MutualMatcher(FeatureMatcher):
    """Matcher con verificación mutua (bidireccional)."""
    
    def __init__(self, distance_threshold: float = 0.7, max_distance: float = 50.0):
        """
        Inicializa el matcher mutuo.
        
        Args:
            distance_threshold: Umbral para el test de ratio
            max_distance: Distancia máxima permitida para matches
        """
        super().__init__(distance_threshold)
        self.max_distance = max_distance
    
    def match_features(self, desc1: np.ndarray, desc2: np.ndarray) -> List[cv2.DMatch]:
        """Empareja características con verificación mutua."""
        if desc1 is None or desc2 is None:
            return []
        
        # Matcher de ida
        bf1 = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        knn_matches_12 = bf1.knnMatch(desc1, desc2, k=2)
        
        # Matcher de vuelta
        bf2 = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        knn_matches_21 = bf2.knnMatch(desc2, desc1, k=2)
        
        # Aplicar test de ratio en ambas direcciones
        good_matches_12 = self._apply_ratio_test(knn_matches_12)
        good_matches_21 = self._apply_ratio_test(knn_matches_21)
        
        # Encontrar matches mutuos
        mutual_matches = []
        for match_12 in good_matches_12:
            for match_21 in good_matches_21:
                if (match_12.queryIdx == match_21.trainIdx and 
                    match_12.trainIdx == match_21.queryIdx):
                    if match_12.distance <= self.max_distance:
                        mutual_matches.append(match_12)
                    break
        
        return mutual_matches
    
    def _apply_ratio_test(self, knn_matches: List[List[cv2.DMatch]]) -> List[cv2.DMatch]:
        """Aplica el test de ratio de Lowe."""
        good_matches = []
        for match_pair in knn_matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.distance_threshold * n.distance:
                    good_matches.append(m)
        return good_matches


class GeometricMatcher(FeatureMatcher):
    """Matcher con filtrado geométrico adicional."""
    
    def __init__(self, distance_threshold: float = 0.7, 
                 geometric_threshold: float = 5.0,
                 min_match_count: int = 10):
        """
        Inicializa el matcher geométrico.
        
        Args:
            distance_threshold: Umbral para el test de ratio
            geometric_threshold: Umbral para filtrado geométrico con homografía
            min_match_count: Número mínimo de matches requeridos
        """
        super().__init__(distance_threshold)
        self.geometric_threshold = geometric_threshold
        self.min_match_count = min_match_count
    
    def match_features(self, desc1: np.ndarray, desc2: np.ndarray,
                      kp1: List[cv2.KeyPoint] = None, 
                      kp2: List[cv2.KeyPoint] = None) -> List[cv2.DMatch]:
        """
        Empareja características con filtrado geométrico.
        
        Args:
            desc1, desc2: Descriptores de las imágenes
            kp1, kp2: Keypoints de las imágenes (necesarios para filtrado geométrico)
        """
        if desc1 is None or desc2 is None:
            return []
        
        # Matching inicial con BF
        bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        knn_matches = bf.knnMatch(desc1, desc2, k=2)
        
        # Aplicar test de ratio
        good_matches = self._apply_ratio_test(knn_matches)
        
        # Filtrado geométrico si tenemos keypoints
        if kp1 is not None and kp2 is not None and len(good_matches) >= self.min_match_count:
            good_matches = self._geometric_filter(good_matches, kp1, kp2)
        
        return good_matches
    
    def _apply_ratio_test(self, knn_matches: List[List[cv2.DMatch]]) -> List[cv2.DMatch]:
        """Aplica el test de ratio de Lowe."""
        good_matches = []
        for match_pair in knn_matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.distance_threshold * n.distance:
                    good_matches.append(m)
        return good_matches
    
    def _geometric_filter(self, matches: List[cv2.DMatch], 
                         kp1: List[cv2.KeyPoint], 
                         kp2: List[cv2.KeyPoint]) -> List[cv2.DMatch]:
        """Filtra matches usando consistencia geométrica con homografía."""
        if len(matches) < self.min_match_count:
            return matches
        
        # Extraer puntos correspondientes
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        # Encontrar homografía con RANSAC
        try:
            M, mask = cv2.findHomography(src_pts, dst_pts, 
                                       cv2.RANSAC, 
                                       self.geometric_threshold)
            
            if M is not None and mask is not None:
                # Filtrar matches usando la máscara de inliers
                inlier_matches = [matches[i] for i in range(len(matches)) if mask[i]]
                return inlier_matches
        except:
            pass
        
        return matches


class MatchingManager:
    """Gestor principal para emparejamiento de características."""
    
    def __init__(self):
        """Inicializa el gestor con diferentes matchers."""
        self.matchers = {
            'bf': BFMatcher(),
            'bf_cross': BFMatcher(cross_check=True),
            'flann_kdtree': FLANNMatcher(algorithm='kdtree'),
            'flann_lsh': FLANNMatcher(algorithm='lsh'),
            'mutual': MutualMatcher(),
            'geometric': GeometricMatcher()
        }
    
    def match_descriptors(self, desc1: np.ndarray, desc2: np.ndarray,
                         matcher_name: str = 'bf',
                         kp1: List[cv2.KeyPoint] = None,
                         kp2: List[cv2.KeyPoint] = None) -> List[cv2.DMatch]:
        """
        Empareja descriptores usando el matcher especificado.
        
        Args:
            desc1, desc2: Descriptores de las imágenes
            matcher_name: Nombre del matcher a usar
            kp1, kp2: Keypoints (necesarios para algunos matchers)
            
        Returns:
            Lista de matches
        """
        if matcher_name not in self.matchers:
            raise ValueError(f"Matcher '{matcher_name}' no disponible. "
                           f"Matchers disponibles: {list(self.matchers.keys())}")
        
        matcher = self.matchers[matcher_name]
        
        if matcher_name == 'geometric' and kp1 is not None and kp2 is not None:
            return matcher.match_features(desc1, desc2, kp1, kp2)
        else:
            return matcher.match_features(desc1, desc2)
    
    def filter_matches_by_distance(self, matches: List[cv2.DMatch], 
                                  max_distance: float) -> List[cv2.DMatch]:
        """Filtra matches por distancia máxima."""
        return [m for m in matches if m.distance <= max_distance]
    
    def filter_matches_by_count(self, matches: List[cv2.DMatch], 
                               top_k: int) -> List[cv2.DMatch]:
        """Mantiene solo los mejores k matches."""
        matches_sorted = sorted(matches, key=lambda x: x.distance)
        return matches_sorted[:top_k]
    
    def get_matched_points(self, matches: List[cv2.DMatch],
                          kp1: List[cv2.KeyPoint], 
                          kp2: List[cv2.KeyPoint]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extrae puntos correspondientes de los matches.
        
        Args:
            matches: Lista de matches
            kp1, kp2: Keypoints de las imágenes
            
        Returns:
            Tuple con arrays de puntos correspondientes
        """
        if not matches:
            return np.array([]), np.array([])
        
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
        
        return pts1, pts2
    
    def visualize_matches(self, img1: np.ndarray, kp1: List[cv2.KeyPoint],
                         img2: np.ndarray, kp2: List[cv2.KeyPoint],
                         matches: List[cv2.DMatch], 
                         title: str = "Matches") -> np.ndarray:
        """
        Visualiza los matches entre dos imágenes.
        
        Args:
            img1, img2: Imágenes
            kp1, kp2: Keypoints
            matches: Lista de matches
            title: Título para la visualización
            
        Returns:
            Imagen con matches dibujados
        """
        # Configurar parámetros de dibujo
        draw_params = dict(matchColor=(0, 255, 0),
                          singlePointColor=None,
                          matchesMask=None,
                          flags=2)
        
        # Dibujar matches
        img_matches = cv2.drawMatches(img1, kp1, img2, kp2, matches, None, **draw_params)
        
        return img_matches
    
    def evaluate_matches(self, matches: List[cv2.DMatch]) -> Dict[str, float]:
        """
        Evalúa la calidad de los matches.
        
        Args:
            matches: Lista de matches
            
        Returns:
            Diccionario con métricas de calidad
        """
        if not matches:
            return {'count': 0, 'mean_distance': 0, 'std_distance': 0}
        
        distances = [m.distance for m in matches]
        
        return {
            'count': len(matches),
            'mean_distance': np.mean(distances),
            'std_distance': np.std(distances),
            'min_distance': np.min(distances),
            'max_distance': np.max(distances)
        }
    
    def compare_matchers(self, desc1: np.ndarray, desc2: np.ndarray,
                        kp1: List[cv2.KeyPoint] = None,
                        kp2: List[cv2.KeyPoint] = None) -> Dict[str, Any]:
        """
        Compara diferentes matchers en los mismos descriptores.
        
        Args:
            desc1, desc2: Descriptores
            kp1, kp2: Keypoints
            
        Returns:
            Diccionario con resultados de cada matcher
        """
        results = {}
        
        for name, matcher in self.matchers.items():
            try:
                if name == 'geometric' and kp1 is not None and kp2 is not None:
                    matches = matcher.match_features(desc1, desc2, kp1, kp2)
                else:
                    matches = matcher.match_features(desc1, desc2)
                
                results[name] = {
                    'matches': matches,
                    'evaluation': self.evaluate_matches(matches)
                }
            except Exception as e:
                results[name] = {
                    'matches': [],
                    'evaluation': {'error': str(e)},
                    'error': str(e)
                }
        
        return results


def remove_duplicate_matches(matches: List[cv2.DMatch]) -> List[cv2.DMatch]:
    """
    Remueve matches duplicados basándose en los índices de keypoints.
    
    Args:
        matches: Lista de matches
        
    Returns:
        Lista de matches sin duplicados
    """
    seen = set()
    unique_matches = []
    
    for match in matches:
        key = (match.queryIdx, match.trainIdx)
        if key not in seen:
            seen.add(key)
            unique_matches.append(match)
    
    return unique_matches


def compute_match_statistics(matches: List[cv2.DMatch], 
                           kp1: List[cv2.KeyPoint], 
                           kp2: List[cv2.KeyPoint]) -> Dict[str, Any]:
    """
    Calcula estadísticas detalladas de los matches.
    
    Args:
        matches: Lista de matches
        kp1, kp2: Keypoints de las imágenes
        
    Returns:
        Diccionario con estadísticas
    """
    if not matches:
        return {'count': 0}
    
    # Distancias de descriptores
    descriptor_distances = [m.distance for m in matches]
    
    # Distancias espaciales entre puntos correspondientes
    spatial_distances = []
    for m in matches:
        pt1 = kp1[m.queryIdx].pt
        pt2 = kp2[m.trainIdx].pt
        dist = np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)
        spatial_distances.append(dist)
    
    return {
        'count': len(matches),
        'descriptor_distances': {
            'mean': np.mean(descriptor_distances),
            'std': np.std(descriptor_distances),
            'min': np.min(descriptor_distances),
            'max': np.max(descriptor_distances)
        },
        'spatial_distances': {
            'mean': np.mean(spatial_distances),
            'std': np.std(spatial_distances),
            'min': np.min(spatial_distances),
            'max': np.max(spatial_distances)
        }
    }


if __name__ == "__main__":
    # Ejemplo de uso
    print("Módulo de emparejamiento de características")
    print("Matchers disponibles: BF, FLANN, Mutual, Geometric")
    
    # Crear gestor
    manager = MatchingManager()
    
    # Crear descriptores de prueba
    desc1 = np.random.rand(100, 128).astype(np.float32)
    desc2 = np.random.rand(100, 128).astype(np.float32)
    
    # Emparejar características
    matches = manager.match_descriptors(desc1, desc2, 'bf')
    print(f"BF Matcher encontró {len(matches)} matches")
    
    # Evaluar matches
    evaluation = manager.evaluate_matches(matches)
    print(f"Distancia media: {evaluation['mean_distance']:.2f}")