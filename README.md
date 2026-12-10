# Espacios de Sobolev y formulación débil de problemas elípticos

Repositorio del proyecto de investigación de la Licenciatura en Matemática, Universidad Nacional Autónoma de Honduras (UNAH).

## Contenido

- `Esp_Sobolev_FormulacionDebil_ProblemasElipticos_Proyecto.pdf`: reporte de investigación sobre espacios de Sobolev, formulación débil de la ecuación de Poisson y aproximación mediante elementos finitos.
- `mallado(FEM).py`: implementación en Python del método de elementos finitos lineales P1 para el problema de Poisson en el cuadrado unidad. Incluye cálculo aproximado del error en norma L2, error nodal y gráficas.
- `requirements.txt`: bibliotecas Python necesarias para ejecutar el programa.

## Requisitos

- Python 3
- NumPy
- SciPy
- Matplotlib

Instala las dependencias con:

```bash
python -m pip install -r requirements.txt
```

## Ejecución

Desde esta carpeta, ejecuta:

```bash
python "mallado(FEM).py"
```

El programa calcula aproximaciones para los niveles de refinamiento `n = 4, 8, 16, 32, 64` y muestra las gráficas correspondientes.
