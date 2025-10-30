# 🚀 Guía de Inicio Rápido

## Instalación Express (5 minutos)

```bash
# 1. Clonar y entrar al directorio
git clone <repo-url>
cd proyecto-registro-imagenes

# 2. Instalar automáticamente
python setup.py

# 3. Abrir notebook
jupyter notebook notebooks/01_exploratory_analysis.ipynb
```

## 📸 Colocar tus Imágenes

Coloca tus 3 imágenes del comedor en:
```
data/original/
├── imagen1.jpg
├── imagen2.jpg
└── imagen3.jpg
```

## 🎯 Objetivos de Referencia

- **Cuadro Virgen**: 117 cm altura
- **Mesa**: 161.1 cm ancho

## 📱 Ejecución Secuencial

1. **Análisis**: `01_exploratory_analysis.ipynb`
2. **Validación**: `02_synthetic_validation.ipynb`  
3. **Pipeline**: `03_main_pipeline.ipynb`

## 🆘 Problemas Comunes

**SIFT no funciona:**
```bash
pip install opencv-contrib-python==4.8.0.74
```

**Memoria insuficiente:**
- Reducir tamaño de imágenes
- Limitar características a 500

**Sin correspondencias:**
- Verificar solapamiento entre imágenes
- Ajustar threshold RANSAC

## 📊 Resultados Esperados

- ✅ 500+ características por imagen
- ✅ 50+ correspondencias por par
- ✅ RMSE < 2.0 píxeles
- ✅ Precisión medición: ±2-5 cm

## 🎉 ¡Listo!

Tu sistema está configurado para crear increíbles panoramas del comedor y realizar mediciones precisas del mundo real.