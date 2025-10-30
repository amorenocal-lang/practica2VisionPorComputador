"""
Paquete para registro y fusión de imágenes.

Este paquete implementa un pipeline completo para:
- Detección de características con múltiples algoritmos
- Emparejamiento robusto de características  
- Registro de imágenes con estimación de homografías
- Fusión de imágenes con técnicas de blending
- Calibración métrica y mediciones del mundo real

Módulos principales:
- feature_detection: Detectores SIFT, ORB, AKAZE, etc.
- matching: Emparejamiento robusto con filtrado de outliers
- registration: Estimación de homografías y fusión de imágenes
- measurement: Calibración métrica y herramientas de medición
- utils: Utilidades generales y funciones de apoyo

Autores: [Tu nombre]
Fecha: Octubre 2025
"""

__version__ = "1.0.0"
__author__ = "[Tu nombre]"
__email__ = "[Tu email]"

# Importar clases principales para facilitar el uso
try:
    from .feature_detection import (
        FeatureDetectionManager,
        SIFTDetector,
        ORBDetector, 
        AKAZEDetector,
        BRISKDetector,
        CustomCornerDetector
    )
    
    from .matching import (
        MatchingManager,
        BFMatcher,
        FLANNMatcher,
        MutualMatcher,
        GeometricMatcher
    )
    
    from .registration import (
        ImageRegistrar,
        HomographyEstimator,
        ImageBlender
    )
    
    from .measurement import (
        MetricCalibrator,
        InteractiveMeasurementTool,
        MeasurementAnalyzer,
        ReferenceObject,
        Measurement
    )
    
    from .utils import (
        Config,
        setup_logging,
        validate_image,
        save_data,
        load_data,
        analyze_image_quality
    )
    
    __all__ = [
        'FeatureDetectionManager', 'SIFTDetector', 'ORBDetector', 'AKAZEDetector', 
        'BRISKDetector', 'CustomCornerDetector',
        'MatchingManager', 'BFMatcher', 'FLANNMatcher', 'MutualMatcher', 'GeometricMatcher',
        'ImageRegistrar', 'HomographyEstimator', 'ImageBlender',
        'MetricCalibrator', 'InteractiveMeasurementTool', 'MeasurementAnalyzer',
        'ReferenceObject', 'Measurement',
        'Config', 'setup_logging', 'validate_image', 'save_data', 'load_data',
        'analyze_image_quality'
    ]

except ImportError as e:
    print(f"Advertencia: No se pudieron importar algunos módulos. Instalar dependencias: {e}")
    __all__ = []