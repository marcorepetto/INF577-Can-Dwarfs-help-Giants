## 1. Naturaleza fundamental de las features

Cada fila representa un **espectro estelar discretizado**:

\[
x = \{f(\lambda_1), f(\lambda_2), \dots, f(\lambda_n)\}
\]

- \(f(\lambda)\): flujo (intensidad de luz) en una longitud de onda específica  
- \(\lambda \in [4503, 7374]\) Å  
- \(n \approx 3776\) bins (o 480 en versión reducida)

No son features independientes. Forman una **señal 1D altamente correlacionada**.

---

## 2. Interpretación física del flujo

El flujo mide cuánta energía emite la estrella en cada longitud de onda.

### 2.1 Continuo espectral
Forma global suave del espectro.

- Aproxima radiación térmica (cuerpo negro)
- Determinado principalmente por temperatura

Comportamiento:

- Estrellas calientes (O, B): más energía en azul (λ cortas)
- Estrellas frías (K, M): más energía en rojo (λ largas)

---

### 2.2 Líneas espectrales (información crítica)

Desviaciones locales del continuo:

- **Absorción** → caídas en el flujo  
- **Emisión** → picos en el flujo  

Causadas por transiciones electrónicas en átomos/moléculas.

Estas son las verdaderas features discriminativas.

---

## 3. Estructura estadística

### 3.1 Alta correlación local

Para bins cercanos:

\[
\text{corr}(f(\lambda_i), f(\lambda_{i+1})) \approx 1
\]

→ Redundancia masiva

---

### 3.2 Baja dimensionalidad intrínseca

Aunque \(n = 3776\), el espectro vive en una variedad de baja dimensión:

- Temperatura efectiva (dimensión dominante)
- Metalicidad
- Gravedad superficial

PCA suele capturar >95% varianza con <100 componentes.

---

## 4. Qué codifica cada región del espectro

### 4.1 Serie de Balmer (hidrógeno)
≈ 4100–6560 Å

- Dominante en tipo A
- Disminuye en O/B (ionización)
- Disminuye en F/G/K/M

→ útil para separar tipos, parcialmente informativo para O vs B

---

### 4.2 Helio (He I, He II)

- He II → tipo O (muy calientes)
- He I → tipo B

→ **feature clave para distinguir O vs B**

---

### 4.3 Metales (Ca II, Fe)

- Más fuertes en estrellas frías (G, K)

→ irrelevante en el test (solo O/B), introduce ruido si no filtras

---

### 4.4 Bandas moleculares

- Aparecen en M (TiO, etc.)

→ completamente irrelevante para el problema final

---

## 5. Efectos instrumentales

### 5.1 Redshift

Desplaza el espectro:

\[
\lambda_{obs} = \lambda_{emit} (1 + z)
\]

→ las líneas cambian de posición

---

### 5.2 Ruido (SNR)

- Fluctuaciones aleatorias
- Afecta principalmente detalles finos

---

### 5.3 Interpolación

- Todos los espectros en grilla común
- Introduce suavizado y correlación artificial

---

## 6. Tipos de información dentro del vector

### 6.1 Global

- Pendiente del espectro  
- Curvatura  

→ temperatura

---

### 6.2 Local

- Profundidad de líneas  
- Ancho de líneas  
- Posición  

→ composición y estado físico

---

### 6.3 Diferencial

\[
f'(\lambda), \quad f''(\lambda)
\]

→ resaltan bordes y picos

---

## 7. Problemas directos

### 7.1 Alta dimensionalidad
- 3776 features
- pocas muestras relativas

---

### 7.2 Bajo SNR efectivo
- muchas dimensiones dominadas por ruido

---

### 7.3 Desalineación (redshift)
- misma línea en distinta posición

---

### 7.4 Clases irrelevantes
- train contiene patrones inexistentes en test

---

## 8. Qué aprende el modelo

\[
y = f(x(\lambda))
\]

En la práctica:

- Detecta patrones locales (líneas)
- Evalúa su intensidad
- Integra forma global

---

## 9. Reinterpretación útil

Las features deben verse como:

- Señal continua en λ  
- Con picos y valles  
- Sobre un fondo suave  

→ problema de **procesamiento de señales**, no tabular clásico

---

## 10. Representaciones más informativas

- Derivadas → resaltan líneas  
- PCA → estructura global  
- Wavelets → multiescala  
- CNN → detectores locales

---

## 11. Conclusión operativa

Las features son:

- Muestras discretas de una función física continua  
- Altamente estructuradas  
- Dominadas por:
  - forma global (temperatura)
  - patrones locales (líneas espectrales)

Modelos que explotan esta estructura superan enfoques tabulares planos.