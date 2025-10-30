"""
Módulo para calibración métrica y medición interactiva.

Este módulo implementa la calibración del sistema usando objetos de referencia
y herramientas interactivas para realizar mediciones en el mundo real.

Autores: [Tu nombre]
Fecha: Octubre 2025
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional, Any, Callable
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.widgets import Button, Slider
import json
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class ReferenceObject:
    """Clase para representar objetos de referencia con dimensiones conocidas."""
    name: str
    real_width: float  # cm
    real_height: float  # cm
    pixel_coordinates: List[Tuple[int, int]]  # [(x1,y1), (x2,y2), ...]
    confidence: float = 1.0
    notes: str = ""


@dataclass
class Measurement:
    """Clase para representar una medición realizada."""
    id: str
    object_name: str
    start_point: Tuple[int, int]
    end_point: Tuple[int, int]
    pixel_distance: float
    real_distance: float  # cm
    scale_factor: float  # pixels per cm
    timestamp: str
    confidence: float = 1.0
    notes: str = ""


class MetricCalibrator:
    """Calibrador métrico usando objetos de referencia."""
    
    def __init__(self):
        """Inicializa el calibrador."""
        self.reference_objects = []
        self.scale_factors = []  # pixels per cm
        self.calibrated = False
        self.mean_scale_factor = 0.0
        self.scale_variance = 0.0
    
    def add_reference_object(self, name: str, real_width: float, real_height: float,
                           pixel_coordinates: List[Tuple[int, int]], 
                           confidence: float = 1.0, notes: str = "") -> None:
        """
        Añade un objeto de referencia para calibración.
        
        Args:
            name: Nombre del objeto
            real_width: Ancho real en cm
            real_height: Altura real en cm
            pixel_coordinates: Lista de coordenadas de píxeles [(x1,y1), (x2,y2)]
            confidence: Confianza en la medición (0-1)
            notes: Notas adicionales
        """
        ref_obj = ReferenceObject(
            name=name,
            real_width=real_width,
            real_height=real_height,
            pixel_coordinates=pixel_coordinates,
            confidence=confidence,
            notes=notes
        )
        
        self.reference_objects.append(ref_obj)
        self._update_calibration()
    
    def _calculate_pixel_distance(self, p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        """Calcula la distancia en píxeles entre dos puntos."""
        return np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
    
    def _update_calibration(self) -> None:
        """Actualiza la calibración basándose en los objetos de referencia."""
        if not self.reference_objects:
            self.calibrated = False
            return
        
        self.scale_factors = []
        
        for ref_obj in self.reference_objects:
            coords = ref_obj.pixel_coordinates
            
            if len(coords) >= 2:
                # Calcular distancia en píxeles
                pixel_dist = self._calculate_pixel_distance(coords[0], coords[1])
                
                # Determinar si es ancho o altura basándose en la orientación
                dx = abs(coords[1][0] - coords[0][0])
                dy = abs(coords[1][1] - coords[0][1])
                
                if dx > dy:  # Más horizontal -> ancho
                    real_dist = ref_obj.real_width
                else:  # Más vertical -> altura
                    real_dist = ref_obj.real_height
                
                if pixel_dist > 0:
                    scale_factor = pixel_dist / real_dist  # pixels per cm
                    weighted_scale = scale_factor * ref_obj.confidence
                    self.scale_factors.append(weighted_scale)
        
        if self.scale_factors:
            # Calcular factor de escala promedio ponderado
            total_weight = sum(ref_obj.confidence for ref_obj in self.reference_objects)
            if total_weight > 0:
                self.mean_scale_factor = sum(self.scale_factors) / total_weight
                self.scale_variance = np.var(self.scale_factors)
                self.calibrated = True
            else:
                self.calibrated = False
        else:
            self.calibrated = False
    
    def pixels_to_cm(self, pixel_distance: float) -> float:
        """Convierte distancia en píxeles a centímetros."""
        if not self.calibrated:
            raise ValueError("Sistema no calibrado. Añadir objetos de referencia primero.")
        
        return pixel_distance / self.mean_scale_factor
    
    def cm_to_pixels(self, cm_distance: float) -> float:
        """Convierte distancia en centímetros a píxeles."""
        if not self.calibrated:
            raise ValueError("Sistema no calibrado. Añadir objetos de referencia primero.")
        
        return cm_distance * self.mean_scale_factor
    
    def get_calibration_info(self) -> Dict[str, Any]:
        """Retorna información sobre la calibración."""
        return {
            'calibrated': self.calibrated,
            'num_references': len(self.reference_objects),
            'mean_scale_factor': self.mean_scale_factor,
            'scale_variance': self.scale_variance,
            'scale_std': np.sqrt(self.scale_variance) if self.scale_variance > 0 else 0,
            'references': [asdict(ref) for ref in self.reference_objects]
        }
    
    def estimate_measurement_uncertainty(self, pixel_distance: float) -> Tuple[float, float]:
        """
        Estima la incertidumbre en una medición.
        
        Args:
            pixel_distance: Distancia en píxeles
            
        Returns:
            Tuple (medición_cm, incertidumbre_cm)
        """
        if not self.calibrated:
            raise ValueError("Sistema no calibrado.")
        
        measurement_cm = self.pixels_to_cm(pixel_distance)
        
        # Incertidumbre basada en la varianza del factor de escala
        scale_std = np.sqrt(self.scale_variance) if self.scale_variance > 0 else 0
        uncertainty_factor = scale_std / self.mean_scale_factor if self.mean_scale_factor > 0 else 0
        uncertainty_cm = measurement_cm * uncertainty_factor
        
        return measurement_cm, uncertainty_cm


class InteractiveMeasurementTool:
    """Herramienta interactiva para realizar mediciones en imágenes."""
    
    def __init__(self, image: np.ndarray, calibrator: MetricCalibrator):
        """
        Inicializa la herramienta de medición.
        
        Args:
            image: Imagen sobre la cual realizar mediciones
            calibrator: Calibrador métrico
        """
        self.image = image
        self.calibrator = calibrator
        self.measurements = []
        self.current_measurement_points = []
        self.fig = None
        self.ax = None
        self.measurement_lines = []
        self.measurement_texts = []
        
        # Estado de la herramienta
        self.measuring_mode = False
        self.measurement_counter = 0
    
    def start_interactive_session(self) -> None:
        """Inicia una sesión interactiva de medición."""
        if not self.calibrator.calibrated:
            print("Advertencia: Sistema no calibrado. Las mediciones serán solo en píxeles.")
        
        # Configurar matplotlib
        self.fig, self.ax = plt.subplots(figsize=(12, 8))
        self.ax.imshow(self.image, cmap='gray' if len(self.image.shape) == 2 else None)
        self.ax.set_title("Herramienta de Medición Interactiva\\nClick para marcar puntos, Enter para confirmar medición")
        
        # Conectar eventos
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)
        
        # Añadir botones
        self._add_control_buttons()
        
        plt.show()
    
    def _add_control_buttons(self) -> None:
        """Añade botones de control a la interfaz."""
        # Botón para limpiar mediciones
        ax_clear = plt.axes([0.02, 0.02, 0.1, 0.04])
        self.btn_clear = Button(ax_clear, 'Limpiar')
        self.btn_clear.on_clicked(self._clear_measurements)
        
        # Botón para guardar mediciones
        ax_save = plt.axes([0.14, 0.02, 0.1, 0.04])
        self.btn_save = Button(ax_save, 'Guardar')
        self.btn_save.on_clicked(self._save_measurements)
        
        # Botón para mostrar estadísticas
        ax_stats = plt.axes([0.26, 0.02, 0.1, 0.04])
        self.btn_stats = Button(ax_stats, 'Stats')
        self.btn_stats.on_clicked(self._show_statistics)
    
    def _on_click(self, event) -> None:
        """Maneja clicks del mouse para marcar puntos de medición."""
        if event.inaxes != self.ax:
            return
        
        if event.button == 1:  # Click izquierdo
            x, y = int(event.xdata), int(event.ydata)
            self.current_measurement_points.append((x, y))
            
            # Dibujar punto
            self.ax.plot(x, y, 'ro', markersize=8)
            
            # Si tenemos dos puntos, crear medición
            if len(self.current_measurement_points) == 2:
                self._create_measurement()
                self.current_measurement_points = []
            
            self.fig.canvas.draw()
    
    def _on_key_press(self, event) -> None:
        """Maneja teclas presionadas."""
        if event.key == 'escape':
            # Cancelar medición actual
            self.current_measurement_points = []
            print("Medición cancelada")
        elif event.key == 'enter':
            # Confirmar medición si hay puntos pendientes
            if len(self.current_measurement_points) == 2:
                self._create_measurement()
                self.current_measurement_points = []
    
    def _create_measurement(self) -> None:
        """Crea una nueva medición con los puntos actuales."""
        if len(self.current_measurement_points) != 2:
            return
        
        p1, p2 = self.current_measurement_points
        pixel_dist = self.calibrator._calculate_pixel_distance(p1, p2)
        
        # Crear medición
        measurement_id = f"M{self.measurement_counter:03d}"
        self.measurement_counter += 1
        
        if self.calibrator.calibrated:
            real_dist, uncertainty = self.calibrator.estimate_measurement_uncertainty(pixel_dist)
            scale_factor = self.calibrator.mean_scale_factor
        else:
            real_dist = pixel_dist  # Sin calibración, usar píxeles
            uncertainty = 0
            scale_factor = 1.0
        
        measurement = Measurement(
            id=measurement_id,
            object_name=f"Object_{self.measurement_counter}",
            start_point=p1,
            end_point=p2,
            pixel_distance=pixel_dist,
            real_distance=real_dist,
            scale_factor=scale_factor,
            timestamp=datetime.now().isoformat(),
            confidence=1.0,
            notes=""
        )
        
        self.measurements.append(measurement)
        
        # Dibujar línea de medición
        line = self.ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'g-', linewidth=2)[0]
        self.measurement_lines.append(line)
        
        # Añadir texto con la medición
        mid_x = (p1[0] + p2[0]) / 2
        mid_y = (p1[1] + p2[1]) / 2
        
        if self.calibrator.calibrated:
            text = f"{measurement_id}: {real_dist:.1f}±{uncertainty:.1f} cm"
        else:
            text = f"{measurement_id}: {pixel_dist:.1f} px"
        
        text_obj = self.ax.text(mid_x, mid_y, text, 
                               bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
                               fontsize=10)
        self.measurement_texts.append(text_obj)
        
        print(f"Medición creada: {text}")
        self.fig.canvas.draw()
    
    def _clear_measurements(self, event) -> None:
        """Limpia todas las mediciones."""
        # Remover líneas y textos
        for line in self.measurement_lines:
            line.remove()
        for text in self.measurement_texts:
            text.remove()
        
        # Limpiar listas
        self.measurements = []
        self.measurement_lines = []
        self.measurement_texts = []
        self.current_measurement_points = []
        self.measurement_counter = 0
        
        self.fig.canvas.draw()
        print("Todas las mediciones limpiadas")
    
    def _save_measurements(self, event) -> None:
        """Guarda las mediciones a un archivo JSON."""
        if not self.measurements:
            print("No hay mediciones para guardar")
            return
        
        # Preparar datos para guardado
        data = {
            'calibration_info': self.calibrator.get_calibration_info(),
            'measurements': [asdict(m) for m in self.measurements],
            'image_shape': self.image.shape,
            'timestamp': datetime.now().isoformat()
        }
        
        # Guardar archivo
        filename = f"measurements_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        try:
            with open(filename, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"Mediciones guardadas en: {filename}")
        except Exception as e:
            print(f"Error al guardar: {e}")
    
    def _show_statistics(self, event) -> None:
        """Muestra estadísticas de las mediciones."""
        if not self.measurements:
            print("No hay mediciones disponibles")
            return
        
        print("\\n=== ESTADÍSTICAS DE MEDICIONES ===")
        print(f"Número total de mediciones: {len(self.measurements)}")
        
        if self.calibrator.calibrated:
            distances = [m.real_distance for m in self.measurements]
            print(f"Distancia promedio: {np.mean(distances):.2f} cm")
            print(f"Distancia mínima: {np.min(distances):.2f} cm")
            print(f"Distancia máxima: {np.max(distances):.2f} cm")
            print(f"Desviación estándar: {np.std(distances):.2f} cm")
        else:
            distances = [m.pixel_distance for m in self.measurements]
            print(f"Distancia promedio: {np.mean(distances):.2f} px")
            print(f"Distancia mínima: {np.min(distances):.2f} px")
            print(f"Distancia máxima: {np.max(distances):.2f} px")
            print(f"Desviación estándar: {np.std(distances):.2f} px")
        
        print("\\nDetalle por medición:")
        for m in self.measurements:
            if self.calibrator.calibrated:
                print(f"  {m.id}: {m.real_distance:.2f} cm ({m.pixel_distance:.1f} px)")
            else:
                print(f"  {m.id}: {m.pixel_distance:.1f} px")
    
    def get_measurements_summary(self) -> Dict[str, Any]:
        """Retorna un resumen de todas las mediciones."""
        if not self.measurements:
            return {'count': 0}
        
        if self.calibrator.calibrated:
            distances = [m.real_distance for m in self.measurements]
            unit = 'cm'
        else:
            distances = [m.pixel_distance for m in self.measurements]
            unit = 'px'
        
        return {
            'count': len(self.measurements),
            'distances': distances,
            'unit': unit,
            'mean': np.mean(distances),
            'std': np.std(distances),
            'min': np.min(distances),
            'max': np.max(distances),
            'calibrated': self.calibrator.calibrated,
            'measurements': [asdict(m) for m in self.measurements]
        }


class MeasurementAnalyzer:
    """Analizador para evaluar mediciones y su incertidumbre."""
    
    def __init__(self):
        """Inicializa el analizador."""
        pass
    
    def analyze_calibration_quality(self, calibrator: MetricCalibrator) -> Dict[str, Any]:
        """
        Analiza la calidad de la calibración.
        
        Args:
            calibrator: Calibrador métrico
            
        Returns:
            Diccionario con análisis de calidad
        """
        info = calibrator.get_calibration_info()
        
        analysis = {
            'quality_score': 0.0,
            'recommendations': [],
            'issues': []
        }
        
        if not info['calibrated']:
            analysis['issues'].append("Sistema no calibrado")
            return analysis
        
        # Evaluar número de referencias
        if info['num_references'] < 2:
            analysis['issues'].append("Pocas referencias para calibración robusta")
            analysis['recommendations'].append("Añadir más objetos de referencia")
        else:
            analysis['quality_score'] += 30
        
        # Evaluar varianza del factor de escala
        if info['scale_std'] / info['mean_scale_factor'] > 0.1:  # >10% variación
            analysis['issues'].append("Alta variabilidad en factores de escala")
            analysis['recommendations'].append("Verificar mediciones de objetos de referencia")
        else:
            analysis['quality_score'] += 40
        
        # Evaluar consistencia
        if info['scale_variance'] < 0.01:
            analysis['quality_score'] += 30
        
        return analysis
    
    def compare_measurements(self, measurements1: List[Measurement], 
                           measurements2: List[Measurement]) -> Dict[str, Any]:
        """
        Compara dos conjuntos de mediciones.
        
        Args:
            measurements1, measurements2: Listas de mediciones
            
        Returns:
            Diccionario con comparación
        """
        if not measurements1 or not measurements2:
            return {'error': 'Necesario al menos una medición en cada conjunto'}
        
        dists1 = [m.real_distance for m in measurements1]
        dists2 = [m.real_distance for m in measurements2]
        
        return {
            'set1_mean': np.mean(dists1),
            'set2_mean': np.mean(dists2),
            'difference': abs(np.mean(dists1) - np.mean(dists2)),
            'relative_difference': abs(np.mean(dists1) - np.mean(dists2)) / max(np.mean(dists1), np.mean(dists2)),
            'set1_std': np.std(dists1),
            'set2_std': np.std(dists2)
        }


def create_calibration_from_known_objects(image: np.ndarray) -> MetricCalibrator:
    """
    Crea una calibración usando los objetos conocidos del problema.
    
    Args:
        image: Imagen del comedor
        
    Returns:
        Calibrador configurado (requiere interacción para marcar objetos)
    """
    calibrator = MetricCalibrator()
    
    print("=== CALIBRACIÓN CON OBJETOS CONOCIDOS ===")
    print("Objetos de referencia disponibles:")
    print("1. Cuadro de la Virgen de Guadalupe: altura = 117 cm")
    print("2. Mesa: ancho = 161.1 cm")
    print()
    print("Use la herramienta interactiva para marcar estos objetos en la imagen.")
    
    return calibrator


if __name__ == "__main__":
    # Ejemplo de uso
    print("Módulo de medición y calibración métrica")
    print("Funcionalidades: Calibración, Medición interactiva, Análisis de incertidumbre")
    
    # Crear imagen de prueba
    test_image = np.zeros((400, 600, 3), dtype=np.uint8)
    cv2.rectangle(test_image, (50, 50), (200, 150), (255, 255, 255), -1)
    cv2.rectangle(test_image, (300, 200), (550, 350), (128, 128, 128), -1)
    
    # Crear calibrador
    calibrator = MetricCalibrator()
    
    # Añadir objeto de referencia de ejemplo
    calibrator.add_reference_object(
        name="Rectángulo test",
        real_width=10.0,  # cm
        real_height=5.0,   # cm
        pixel_coordinates=[(50, 50), (200, 50)],  # Ancho
        confidence=1.0
    )
    
    print(f"Calibración completada. Factor de escala: {calibrator.mean_scale_factor:.2f} px/cm")
    print(f"Estado: {'Calibrado' if calibrator.calibrated else 'No calibrado'}")
    
    # Ejemplo de medición
    pixel_dist = 100
    if calibrator.calibrated:
        cm_dist, uncertainty = calibrator.estimate_measurement_uncertainty(pixel_dist)
        print(f"Medición: {pixel_dist} px = {cm_dist:.2f} ± {uncertainty:.2f} cm")