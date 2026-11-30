# BB-RCA: Evolución diferencial en red con ranking, acoplamiento y adaptación

**Proyecto final · Fundamentos de Computación Inteligente**
Maestría en Ingeniería (énfasis Ingeniería de Sistemas y Computación), Universidad del Valle (EISC)
Autor: Andrés Julián Escobar Cardona · Modalidad: Opción 2, reproducción de artículo

---

## 1. De qué trata

Este repositorio reproduce parcialmente el artículo de Llanos-Mosquera et al. (2022), donde el algoritmo **Barabási Best (BB)** organiza una población de evolución diferencial sobre una red libre de escala (Barabási-Albert). BB tiene una limitación práctica: su ruleta de selección necesita conocer el valor óptimo f* de la función, algo que casi nunca se sabe.

Se propone **BB-RCA**, que elimina esa dependencia con tres cambios acumulables:

| Letra | Componente | Qué hace |
|---|---|---|
| **R** | Ranking | Elige padres por su posición entre los vecinos, P(i) = 1 / (pos_i · H_d), en lugar de usar la distancia a f*. |
| **C** | Acoplamiento | En cada generación, el k-ésimo mejor individuo ocupa el k-ésimo nodo con más conexiones (hub). |
| **A** | Adaptación | Los parámetros F y CR se aprenden al estilo JADE: F ~ Cauchy(μF, 0,1), CR ~ N(μCR, 0,1) y μ ← (1−c)·μ + c·media(éxitos), con c = 0,1. |

### Resultados principales (10 variables, 51 corridas por función, 50 000 evaluaciones)

| Algoritmo | Éxito global |
|---|---|
| DE clásico | 48 % |
| BB (caso base) | 47 % |
| BB + R + C (sin A) | 39 % |
| **BB-RCA** | **81 %** |
| JADE (referencia) | 85 % |

- La **adaptación (A)** explica casi todo el avance (Shapley ≈ +33,8 puntos). R y C solos no mejoran, y si entran antes que A el éxito cae por debajo del caso base.
- Un **grafo completo** con R + A logra 80 %: la estructura con hubs no era necesaria (hipótesis H5 rechazada).
- **Réplica:** se reproduce 1 de las 6 afirmaciones del artículo (BB supera a DE); el artículo no precisa cómo se combinan las soluciones, por lo que se evaluaron tres lecturas del operador.

Éxito = error ≤ 1e-8. Las comparaciones usan Mann-Whitney con corrección de Holm, tamaño de efecto A12 e intervalos bootstrap al 95 %.

---

## 2. Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `2602755_PF_FCI_Andres_Escobar.pdf` | Informe técnico del proyecto (artículo, 13 páginas). |
| `AnexoA_BBRCA_AndreEscobar.py` | Anexo A: todo el código en un solo archivo (funciones de prueba, redes, variantes R/C/A, evolución diferencial, experimentos, estadística, tablas, figuras y pruebas). |
| `index.html` | Presentación técnica interactiva del proyecto (se abre con el navegador). |
| `README.md` | Esta guía. |

> **Importante:** el script guarda sus resultados en carpetas hermanas de la carpeta donde está el `.py` (`../out` y `../latex`). Por eso, para no ensuciar el repositorio, se recomienda ejecutarlo desde una carpeta de trabajo como se indica en la sección 4.

---

## 3. Requisitos

- Python 3.9 o superior (probado con 3.13)
- `numpy`, `scipy`, `matplotlib`, `networkx`

```bash
pip install numpy scipy matplotlib networkx
```

No requiere GPU ni conexión a internet. Usa 2 procesos en paralelo.

---

## 4. Cómo reproducir

### 4.1 Preparar la carpeta de trabajo

```bash
git clone https://github.com/ajulescobar/<nombre-del-repositorio>.git
cd <nombre-del-repositorio>

mkdir -p ejecucion/python
cp AnexoA_BBRCA_AndreEscobar.py ejecucion/python/
cd ejecucion/python
```

Los resultados quedarán en `ejecucion/out/` (datos `.npz` y `.json`) y `ejecucion/latex/` (figuras `figs3/` y tablas `tabs3/`), ambas creadas automáticamente.

### 4.2 Ejecutar

```bash
# 1) Verificar que el motor funciona (≈ 2 s)
python AnexoA_BBRCA_AndreEscobar.py test
# salida esperada: TODOS LOS TESTS OK

# 2) Ejecutar los experimentos (≈ 15 a 30 min según el equipo)
python AnexoA_BBRCA_AndreEscobar.py run

# 3) Generar tablas, figuras y cifras del texto
python AnexoA_BBRCA_AndreEscobar.py report

# Todo en un solo paso
python AnexoA_BBRCA_AndreEscobar.py all
```

Detalles útiles:

- `run` acepta experimentos por nombre, por ejemplo `run E2b E5`, y **omite los `.npz` que ya existen**, así que se puede interrumpir y continuar.
- `report` necesita que los experimentos ya hayan corrido (si falta algún `.npz` marcará `FileNotFoundError`). Ejecute primero `run` completo.
- Reproducibilidad: semilla base **2602755**; cada celda (experimento, función, algoritmo) usa `SeedSequence([2602755, id])` con un identificador fijo, de modo que los resultados no dependen del orden ni del número de procesos.

### Experimentos

| Id | Contenido |
|---|---|
| E1 | Réplica del artículo base: 5 algoritmos, 5 funciones de 2 variables, 3 lecturas del operador |
| E2a | BB-RCA con el presupuesto de evaluaciones del artículo |
| E2b | Comparación principal en 10 variables (DE, BB, BB-RCA, JADE y variantes) |
| E3 | Escalamiento a 30 variables |
| E4 | Sensibilidad a m, tamaño de población y recableado |
| E5 | Diagnósticos: ventaja selectiva, CR aprendido, exposición a la élite |
| E6 | Variantes que completan el diseño factorial 2³ |
| E8 | Diversidad de la población |

### Funciones de prueba

Sphere, Rosenbrock, Griewank, Ackley, Rastrigin y Schwefel (10 variables), más las versiones desplazadas y rotadas Rastrigin-R y Ackley-R; y Beale, Camel3, Camel6 y Ackley 2D para la réplica.

---

## 5. Cómo usar el motor en su propio código

```python
import importlib.util
spec = importlib.util.spec_from_file_location("bbrca", "AnexoA_BBRCA_AndreEscobar.py")
b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)

p = b.make_problem("Rastrigin", 10)
res = b.run(p, b.CF["BB-RCA"], R=10, T=200, seed=1)
print(res["best"][:, -1])        # mejor error final de cada corrida
```

Configuraciones disponibles en `b.CF`: `DE, SW, SW-Best, SF, BB, BB-R, BB-RC, BB-RCA, JADE, R-pan, RA-pan, RCA-ER, RCA-Reg`.

---

## 6. Cita

> Llanos-Mosquera, J. M., et al. (2022). Algoritmos evolutivos guiados por redes complejas (artículo base de esta reproducción).

Verifique la referencia completa en el artículo PDF del proyecto.
