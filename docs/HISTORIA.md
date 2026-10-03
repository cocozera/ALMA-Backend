# Historia del desarrollo — Backend de ALMA

Registro cronológico del desarrollo del backend, con las decisiones tomadas, su
justificación y los resultados medidos en cada etapa. Fuente para la redacción
del documento de tesis (secciones de diseño, experimentación y resultados).

---

## 1. Dataset maestro de medicamentos (14-jul-2026)

**Problema**: el modelo de clasificación necesita una base estructurada de los
medicamentos comercializados en Argentina. Se disponía de tres fuentes públicas
con formatos y coberturas distintas.

**Fuentes** (Portal Nacional de Datos Abiertos / PAMI):

| Fuente | Filas | Aporte |
|---|---|---|
| Vademécum Nacional de Medicamentos 2018 | 59 | nombre comercial, genérico, concentración separada, forma |
| PAMI - listado para farmacias (CSV) | 8.390 | principio activo, marca, presentación con dosis embebida, laboratorio |
| PAMI - listado para afiliados (XLSX) | 8.390 | droga, marca, presentación, laboratorio |

**Decisiones**:
- Deduplicación por la terna (marca, principio activo, dosis) normalizada
  (minúsculas, sin acentos): los dos listados PAMI se solapan casi por completo.
- Extracción de la dosis por expresión regular desde la presentación PAMI
  ("50/500 mg comp.rec.x 20" → dosis "50/500 mg", forma "comp.rec."), cubriendo
  patrones como "12.5 mg", "5/50 mg", "0.5%", "50mcg/ml".
- Backfill de dosis desde el nombre de marca cuando la presentación no la trae
  ("IBUPIRAC 600 MG"), excluyendo accesorios (en lancetas, "30G" es calibre de
  aguja, no dosis).
- Descarte de filas corruptas de origen (una línea partida en el CSV del VNM).
- La columna `fuentes` conserva la trazabilidad de cada registro.

**Resultado**: `data/maestro/medicamentos_master.csv` con **5.946 medicamentos
únicos** (de 16.839 filas leídas), 4.257 marcas y 993 principios activos.

---

## 2. Modelo de clasificación de tokens: CRF (14/16-jul-2026)

**Tarea**: dado el texto que un OCR extrae de una caja, etiquetar cada token
como MARCA, DROGA, DOSIS u O (ruido: lote, vencimiento, leyendas legales,
laboratorio, códigos), con esquema BIO.

**Decisión de arquitectura**: se evaluó usar un transformer preentrenado (BETO)
y se descartó: para una tarea de 4 clases con vocabulario acotado, un CRF
(Conditional Random Field) entrena en CPU en segundos, infiere en milisegundos,
pesa 2 MB y es interpretable (los pesos aprendidos pueden inspeccionarse). La
robustez del sistema no proviene de un modelo pesado sino del pipeline completo
(preprocesamiento → OCR → clasificación → validación → TTS).

**Datos de entrenamiento sintéticos**: cada medicamento del maestro se convierte
en secuencias tipo-caja que imitan un envase argentino real: marca (a veces
repetida en varias caras y en distintas capitalizaciones), principio activo,
dosis, fórmula cualicuantitativa ("Cada comprimido contiene: paracetamol 500 mg
excipientes c.s."), clases terapéuticas como negativos difíciles ("Analgésico",
"Antibiótico"), lote, vencimiento, leyendas legales, laboratorio, sitio web,
teléfono 0800, precio PVP, códigos de barras y símbolos de logos. Sobre esas
secuencias se simulan errores de OCR: confusiones de caracteres (O/0, l/1, S/5),
pérdida de tildes, caracteres caídos o duplicados, tokens partidos
("Parace tamol") y fusionados ("500mg"), y lecturas parciales.

**Metodología**: partición 80/20 **por medicamento** (el test contiene solo
medicamentos nunca vistos); gazetteers construidos únicamente con el split de
train; métrica principal F1 a nivel entidad (seqeval; una entidad cuenta solo si
todos sus tokens fueron etiquetados correctamente).

**Experimentos** (notebook 02):
- Búsqueda de hiperparámetros: 15 configuraciones aleatorias de c1/c2 en escala
  logarítmica, validación cruzada de 3 folds agrupada por medicamento.
  Mejor configuración: c1=c2≈0.002.
- Validación cruzada 5 folds: F1 = 0.9801 ± 0.0023 (resultado estable).
- Curva de robustez al ruido OCR: F1 0.978 (sin ruido) → 0.949 (40% de tokens
  corrompidos). Degradación gradual: argumento central para el preprocesamiento.
- Curva de aprendizaje: F1 0.928 (10% de los medicamentos) → 0.970 (100%).
  Justifica empíricamente la unificación de los tres datasets.
- Estudio de ablación: **hallazgo contraintuitivo** — sin gazetteers el F1 sube
  de 0.9701 a 0.9748 en medicamentos no vistos. Explicación: ante una marca
  desconocida, el gazetteer informa "no es una marca conocida" y confunde al
  modelo. El grupo de features más valioso resultó el contexto ±2 (sin él, F1
  cae a 0.9548): evidencia de que el modelado secuencial era la elección
  correcta.

**Resultado final**: F1 a nivel entidad **0.9701** sobre medicamentos no vistos
(DOSIS 0.996, DROGA 0.971, MARCA 0.950), latencia 0.1 ms por secuencia.

**Limitación reconocida**: train y test provienen del mismo generador sintético;
los números son optimistas respecto del desempeño con fotos reales. Esta
limitación motivó la evaluación con imágenes reales (sección 6).

---

## 3. Corrección post-OCR, iteraciones v1 y v2: enfoque generativo (16/17-jul-2026)

**Problema**: el CRF etiqueta bien tokens dañados ("T4FIR0L" es MARCA), pero la
palabra sigue rota y el sistema debe verbalizarla. Se necesita reconstruir la
forma limpia. Se descartó el fuzzy matching por decisión de diseño: los patrones
de error del OCR deben ser **aprendidos** por un modelo (corrección post-OCR
aprendida), no resueltos por comparación de cadenas.

**Arquitectura v1/v2**: seq2seq a nivel de caracteres (encoder GRU bidireccional
+ decoder GRU con atención, ~1.47M parámetros), entrenado con pares
(palabra corrompida → palabra limpia) generados desde el vocabulario del maestro
con el mismo simulador de errores. Confianza = media geométrica de las
probabilidades por carácter.

**Regla de seguridad sanitaria (invariante de todo el proyecto)**: la DOSIS
nunca pasa por un modelo generativo — un modelo que "adivina" puede alucinar un
número, y comunicar una dosis equivocada es un riesgo sanitario. La dosis solo
recibe sustituciones determinísticas imposibles de alucinar (O→0, S→5 en
contexto numérico) y validación contra un patrón de dosis.

**Resultados v1**: rompía el 12% de las palabras que llegaban sanas
(sobre-corrección, solo 20% de pares identidad en el entrenamiento) y el umbral
de confianza fijado a priori en 70% resultó mal calibrado: aceptaba el 97% de
las lecturas con solo 67% de exactitud.

**Correcciones v2**: ~40% de pares identidad, 12 épocas, doble evaluación
(palabras conocidas con errores nuevos = escenario de producción con vocabulario
cerrado; palabras nunca vistas = medicamentos futuros), y umbral elegido
empíricamente con curva de calibración (objetivo: exactitud aceptada ≥ 95%).
Se agregó una verificación de léxico binaria (la palabra emitida debe existir en
el vocabulario del maestro; membresía exacta, no similitud).

**Resultados v2**: la seguridad funcionó (bloqueó el 99.95% de las correcciones
incorrectas; lo aceptado tenía 99.7% de exactitud) pero el umbral necesario fue
0.99 y la **cobertura quedó en 6.15%**: el sistema rechazaba 15 de cada 16
lecturas. Diagnóstico: el problema es estructural del enfoque generativo — el
modelo escribe letra por letra y puede inventar, lo que obliga a umbrales
paralizantes. Exactitud con un error de OCR: 76.6%, insuficiente.

**Lección metodológica adicional**: los entrenamientos no eran reproducibles
entre corridas (faltaba fijar la semilla de PyTorch); se incorporó
`torch.manual_seed(42)` desde la v3.

---

## 4. Corrección post-OCR v3: clasificador sobre vocabulario cerrado (18-jul-2026)

**Rediseño**: el vocabulario de medicamentos argentinos es cerrado y está
completo en el maestro (4.037 palabras de marcas y principios activos, saneadas
de puntuación de borde). El problema no es generar texto: es **reconocer** cuál
de las palabras válidas llegó dañada. Nuevo modelo: encoder BiGRU de caracteres
+ softmax sobre las 4.037 clases (~2.57M parámetros).

**Propiedades**:
- Aprende las distorsiones del OCR igual que el enfoque anterior (mismos datos).
- **No puede alucinar por construcción**: solo emite palabras existentes. La
  verificación de léxico de la v2 queda incorporada a la arquitectura.
- Confianza = probabilidad softmax entre alternativas concretas (mejor calibrada).
- Trade-off aceptado: un medicamento nuevo requiere re-entrenar (~4 minutos).
  El alcance del proyecto excluye medicamentos posteriores a su inicio.

**Evaluación**: mismas palabras, errores de OCR generados con semilla distinta
(el modelo ve todas las palabras pero nunca los errores del test).

**Resultados v3 vs v2**:

| Métrica | v2 (generativo) | v3 (clasificador) |
|---|---|---|
| Palabra sana (k=0) | 0.946 | 0.997 |
| 1 error de OCR | 0.766 | 0.988 |
| 2 errores | 0.600 | 0.976 |
| 3 errores | 0.470 | 0.955 |
| Cobertura | 6.15% | **96.6%** |
| Exactitud de lo aceptado | 99.7% | 98.7% |

El rediseño de generación a reconocimiento resolvió el problema de cobertura
manteniendo la exactitud. La iteración fallida (v1/v2) se conserva documentada:
motiva y justifica la arquitectura final.

---

## 5. Pipeline de inferencia (18-jul-2026)

`src/alma_model/pipeline.py` — `identificar(texto_ocr, umbral=0.70)` encadena:

1. CRF: etiquetado con probabilidades marginales como confianza. Por entidad se
   toma el **mínimo** de sus tokens (criterio conservador: la entidad vale lo
   que vale su token más dudoso).
2. Clasificador de léxico para las palabras de marca y droga (confianza final =
   mínimo entre CRF y clasificador).
3. Reglas determinísticas para la dosis.
4. Decisión por campo: si la confianza no supera el umbral, el campo se rechaza
   y se emite la alerta "no se pudo leer con claridad, volvé a intentar".

El umbral inicial de 0.70 se fijó como punto de partida conservador; se
recalibrará con la evaluación sobre fotos reales.

**Evaluación end-to-end sintética** (notebook 05; 1.187 medicamentos de test,
cajas sintéticas):

| Campo | Cobertura | Exactitud de aceptadas |
|---|---|---|
| Marca | 91.7% | 96.9% |
| Droga | 75.4% | 97.1% |
| Dosis | 97.1% | 92.8% |

Identificación completa correcta (los tres campos): **61.8%**. Debilidades
identificadas: cobertura de droga (el umbral penaliza la droga embebida en la
fórmula legal) y exactitud de dosis (motivó las reglas de la sección 7).

---

## 6. OCR real: Tesseract + OpenCV (18-jul-2026)

`src/alma_ocr/`: preprocesamiento (OpenCV) + extracción de texto (Tesseract 5.5.2,
español, con la confianza propia de Tesseract como señal de calidad de captura)
+ `identificar_desde_imagen()`, el pipeline completo foto → identificación.

**Hallazgos de la primera foto real** (caja de IBUPIRAC 600 fotografiada sobre
un teclado, texto blanco sobre caja azul):

1. **La binarización adaptativa destruyó la lectura** (confianza Tesseract
   24/100, texto irrecuperable). Contrario a lo esperado según la literatura de
   preprocesamiento para OCR: los envases usan texto claro sobre fondos de color
   y patrones decorativos que la binarización convierte en ruido. Tesseract
   rinde mejor recibiendo escala de grises directa. La binarización se retiró
   del pipeline por defecto.
2. **El fondo de la escena contamina la lectura**: Tesseract leía las teclas del
   teclado. Se agregó detección y recorte de la caja (contorno más grande de la
   escena, con fallback a imagen completa si la detección no es confiable).
3. **Configuración de segmentación de Tesseract**: psm 4 (líneas de tamaño
   variable) rinde muy por encima de psm 6 (bloque uniforme) en cajas, que
   mezclan tipografías enormes (marca) con diminutas (leyendas).

**Resultado en la foto 1 tras los ajustes**: confianza Tesseract 24→79/100;
marca IBUPIRAC (conf 0.90) y droga ibuprofeno (conf 0.82) correctas; dosis
correctamente rechazada con alerta (el OCR leyó "600. ma" — "ma" no es una
unidad válida y las reglas no inventan unidades).

---

## 7. Reglas de seguridad semántica de la dosis (18-jul-2026)

**Detonante**: en la misma foto real, la variante sin preprocesamiento leyó
"3%" de un elemento gráfico del diseño. Ese "3%" atravesó todas las defensas:
el CRF lo etiquetó DOSIS con confianza 0.99 (tiene formato perfecto de dosis) y
la validación de patrón lo aprobó (es un formato válido). Una dosis inexistente
aceptada con alta confianza: el modo de falla más peligroso del sistema, no
anticipado por el diseño original. La validación de formato verifica sintaxis,
no plausibilidad.

**Reglas incorporadas** al pipeline:

1. **Coherencia**: la dosis solo se informa si la marca o la droga también
   fueron aceptadas. Una dosis huérfana no aporta información útil (¿dosis de
   qué?) y es riesgosa.
2. **Validación cruzada contra el maestro**: la dosis leída debe existir entre
   las dosis registradas (ANMAT/PAMI) para la marca o la droga identificada.
   Membresía exacta (sí/no), sin similitud. Si el maestro no registra dosis
   para ese medicamento, se rechaza por prudencia.

**Defensa en profundidad resultante** — para comunicar una dosis, la lectura
debe superar cinco filtros: confianza del CRF ≥ umbral, formato válido, ninguna
etapa generativa, acompañamiento de marca/droga aceptada, y existencia en el
registro oficial para ese medicamento.

Con esto el dataset maestro cumple tres roles en la arquitectura: fuente de
entrenamiento de los modelos, léxico del clasificador, y validador semántico de
la salida.

**Trade-off deliberado**: estas reglas pueden reducir la cobertura de dosis; se
priorizó exactitud sobre cobertura en el campo de mayor riesgo sanitario.

---

## 8. Primera evaluación con fotos reales y refinamiento de reglas (18-jul-2026)

Se construyó un conjunto de evaluación real: 6 fotos de cajas del botiquín
(IBUPIRAC 600, ERNEX ROSA, FABOGESIC PLEN, MUPAX, PALDAR H, TAFIROL FORTE) con
su verdad de referencia etiquetada a mano (`data/fotos/verdad.csv`). La muestra,
aunque chica, resultó variada: incluye un caso estándar, un compuesto de dos
principios activos, variantes comerciales no registradas en el maestro
(ERNEX ROSA, PALDAR H), una dosis ausente del registro (TAFIROL FORTE 650 mg) y
envases sin concentración clásica (polvo, crema).

**Resultado de la primera pasada** (umbral 0.70, con preprocesamiento): la
exactitud de marca entre las aceptadas fue **0%**. El análisis por foto reveló
tres modos de falla no anticipados:

1. **Entidades de basura con alta confianza**: el CRF etiquetó "A 3" (ruido del
   borde de una caja) como marca y se aceptó con confianza 0.96, porque los
   tokens cortos y numéricos esquivaban al clasificador de léxico — ninguna
   validación los tocaba. Análogo en versión leve: "IBUPIRAC 600 SS" y
   "mupirocina /" (basura adherida a entidades correctas).
2. **Palabras del léxico que no identifican un medicamento**: "Crema" (de la
   caja de MUPAX) fue aceptada como marca — la palabra existe en el léxico
   porque integra nombres de marca, pero sola es una forma farmacéutica.
   Variante en droga: "sódico" (la sal de "diclofenac sódico") aceptada sola.
3. **División de probabilidad entre clases equivalentes**: la entrada
   "Diclofenac" repartía su probabilidad entre las clases "diclofenac" (droga)
   y "DICLOFENAC" (palabra de marca) — la misma palabra en distinta
   capitalización — y ninguna alcanzaba el umbral.

**Refinamientos incorporados** (todos determinísticos, sin re-entrenar):

- **Post-filtro de entidades**: se descartan tokens sin letras, cortos o
  numéricos; cada palabra restante debe ser validada por el clasificador con
  confianza sobre el umbral; si ninguna sobrevive, la entidad se rechaza.
- **Stopwords de forma farmacéutica** para marca ("crema", "polvo", "gel", …):
  una marca compuesta solo por ellas se rechaza.
- **Stopwords de sales químicas** para droga ("sódico", "clorhidrato",
  "mesilato", …): se excluyen del valor; si no queda nada, se rechaza.
- **Agrupación de clases equivalentes en inferencia**: las clases que son la
  misma palabra normalizada suman sus probabilidades ("Diclofenac" → 0.95).
- **Dosis compuestas**: la validación cruzada acepta también los componentes de
  una dosis compuesta del registro ("50/4 mg" habilita "50 mg" y "4 mg"),
  manteniendo la membresía exacta.

**Resultado tras los refinamientos**: de 16 campos con verdad conocida,
**9 correctos, 1 incorrecto y 6 rechazos seguros** (con alerta de reintento).
El único error restante ("PLEN" como marca) se origina en el OCR, que fragmentó
el logotipo estilizado de "Fabogesic"; su mitigación corresponde a la captura
guiada en la aplicación móvil. Ningún campo incorrecto de dosis fue aceptado.

**Métricas finales sobre las 6 fotos** (umbral 0.70, con preprocesamiento):

| Campo | Cobertura | Exactitud de aceptadas |
|---|---|---|
| Droga | 100% | 100% |
| Dosis | 50% | 100% |
| Marca | 33% | 50% |

Sin preprocesamiento, la droga cae a 67%/75% y la exactitud de marca a 0%:
primera cuantificación empírica del aporte de la etapa OpenCV.

Lecturas para la tesis: (a) la evaluación sintética no anticipó ninguno de los
tres modos de falla — la evaluación con datos reales es insustituible; (b) el
sistema degrada hacia el rechazo seguro, no hacia la respuesta incorrecta:
ninguna dosis incorrecta fue comunicada; (c) las lagunas del registro oficial
(dosis 650 mg inexistente, variantes comerciales ausentes) imponen un techo a
la cobertura que no depende del software propio; (d) el cuello de botella
restante es la lectura de la marca: los envases la imprimen como logotipo
estilizado (tipografías diseñadas, efectos metalizados, símbolos adheridos) y
el OCR está entrenado para texto plano — la droga, siempre en tipografía
simple, alcanzó 100%/100%. Mitigaciones identificadas: captura guiada y
reintento por campo en la aplicación, y comunicación de información parcial
("medicamento de mupirocina en crema al 2%") cuando la marca no valida.

---

## 9. Ampliación del conjunto de evaluación y ajustes finos (21-jul-2026)

Se amplió el conjunto de fotos reales de 6 a 29 cajas (`data/fotos/`), abarcando
más laboratorios, formas farmacéuticas (comprimidos, cremas, gotas óticas,
cápsulas blandas, sobres) y varios compuestos de dos o tres principios activos
(Ibupirac Migra, Pausafren-T, Sertal Compuesto, Sincerum, Next T-Forte). El
`verdad.csv` se etiquetó verificando cada caja contra el registro maestro.

Dos ajustes incorporados a partir del lote de 14 fotos:

1. **Limpieza de puntuación de bordes** en el reconocimiento de entidades: el OCR
   adhiere comillas, símbolos ® y puntos a las palabras ("ALERCAS\"",
   "Reliverán"", "Enantyum®"), lo que hundía la confianza del clasificador sobre
   marcas legibles. Se recortan los signos de los extremos antes de clasificar,
   recuperando marcas antes perdidas.
2. **Convención de compuestos en la evaluación**: la verdad de referencia admite
   varias drogas separadas por "|" (un envase de dos principios activos se
   considera acertado si el sistema reconoce cualquiera de ellos), reflejando que
   leer una de las dos drogas de un compuesto es un resultado correcto.

Estas cajas ampliadas incorporan además casos de control adicionales sin registro
exacto en el maestro (Geniol Forte 650 mg, Next T-Forte), que permiten seguir
midiendo el comportamiento del sistema ante lagunas del vademécum.

Al analizar la primera corrida sobre 29 fotos se detectaron dos aparentes errores
de dosis que resultaron ser artefactos de la medición, no fallas del sistema:
una diferencia de espaciado ("1g" vs "1 g") y, en un compuesto (Next T-Forte), la
lectura de la dosis de la fenilefrina (10 mg) en lugar de la del paracetamol
(650 mg) — ambas dosis están impresas en el envase. Se corrigió la comparación
para ignorar espacios internos y para admitir, en los compuestos, las dosis de
cualquiera de los principios activos. Se agregaron además "blanda"/"blandas" y
"vitamina" a las palabras que no pueden constituir una marca por sí solas.

**Métricas finales sobre las 29 fotos** (umbral 0.70, con preprocesamiento):

| Campo | Cobertura | Exactitud de aceptadas |
|---|---|---|
| Droga | 58.6% | 100% |
| Dosis | 19.0% | 100% |
| Marca | 41.4% | 66.7% |

Sin preprocesamiento la droga cae a 51.7%/86.7% y la marca a 31.0%/44.4%,
confirmando el aporte de la etapa OpenCV. Resultados centrales:

- **Ninguna dosis incorrecta fue comunicada en 29 envases reales** (exactitud de
  dosis 100%): la defensa en profundidad de la dosis cumple su objetivo de
  seguridad, al costo de una cobertura baja (19%) por las lagunas del registro y
  el umbral conservador.
- **La droga alcanza exactitud perfecta** entre las aceptadas: es el campo más
  confiable, por imprimirse siempre en tipografía simple.
- **La marca es el cuello de botella** de la identificación completa (0/29 casos
  con los tres campos simultáneamente correctos): los envases imprimen el nombre
  comercial como logotipo estilizado (tipografías diseñadas, efectos, símbolos
  adheridos) que el OCR fragmenta. Ante esto el sistema rechaza en lugar de
  arriesgar. Mitigaciones: captura guiada por la aplicación y comunicación de
  información parcial ("es fexofenadina en comprimidos") cuando la marca no valida.

---

## 10. API HTTP (FastAPI) (21-jul-2026)

Con el pipeline validado sobre fotos reales, se expuso el backend como servicio
HTTP para que la aplicación Android (Flutter) lo consuma. Módulo `src/alma_api/`
sobre FastAPI:

- `GET /salud`: estado del servicio y modelos cargados.
- `POST /identificar`: recibe la foto de la caja (multipart) y devuelve la
  identificación estructurada (marca, droga, dosis) con la confianza de cada
  campo, las alertas de relectura, la confianza de lectura de Tesseract y el
  texto crudo del OCR (para trazabilidad). Parámetros opcionales de umbral de
  confianza y de activación del preprocesamiento.

La imagen se procesa en memoria (sin escribir a disco): los bytes recibidos se
decodifican con OpenCV y se pasan al mismo pipeline usado en la evaluación. Los
modelos se cargan una sola vez al iniciar el proceso (carga perezosa cacheada).
Se validan tipo de archivo (JPEG/PNG/WebP), tamaño máximo e integridad de la
imagen, devolviendo códigos HTTP apropiados (415, 413, 400). FastAPI genera la
documentación interactiva (OpenAPI/Swagger) en `/docs`.

Verificado end-to-end con fotos reales del conjunto de evaluación: la API
responde con la misma identificación que el pipeline local, incluidas las
alertas de seguridad (p. ej. dosis de IBUPIRAC rechazada por baja confianza del
OCR). Con esto el backend queda completo de extremo a extremo:
foto → preprocesamiento → OCR → clasificación → validación → respuesta JSON.

---

## 11. Empaquetado y despliegue (Docker) (21-jul-2026)

Se empaquetó el backend en un contenedor Docker para un despliegue reproducible.
La motivación principal es que **Tesseract es una dependencia del sistema** (no un
paquete de Python): el contenedor incluye Tesseract, el paquete de idioma español,
las dependencias de Python y los modelos entrenados, de modo que el servicio se
levanta con un solo comando (`docker compose up --build`) en cualquier servidor.

Decisiones de empaquetado: se separó un `requirements-api.txt` con solo las
dependencias de ejecución (sin las herramientas de entrenamiento como Jupyter o
matplotlib) y se instala PyTorch en su versión CPU-only, evitando descargar las
librerías de CUDA (~2 GB) que no se usan al servir en un servidor sin GPU. La
imagen copia únicamente el código, los dos modelos vigentes (CRF y clasificador),
el dataset maestro y los gazetteers.

Los diagramas de arquitectura (cliente–servidor) y de flujo de decisión quedaron
documentados en `docs/arquitectura.md`. La decisión arquitectónica de fondo: el
modelo se ejecuta **en el servidor**, no en el teléfono; la aplicación móvil solo
captura la imagen y reproduce el resultado por voz (TTS on-device). Esto implica
que el sistema requiere conexión a internet, limitación que se declara en el
alcance.

---

La construcción de la imagen recién pudo verificarse al cierre del desarrollo
(oct 2026), al disponer de Docker en el equipo de trabajo. El primer intento
falló y fue informativo: las versiones fijadas de las dependencias no coincidían
con las del entorno en el que se habían entrenado y evaluado los modelos
(scikit-learn figuraba en una versión anterior a la instalada). Se alinearon con
el entorno real y la imagen pasó a usar la misma versión de Python, dado que el
modelo CRF se conserva serializado y no conviene cruzar versiones. Con eso, el
sistema completo —base de datos, migraciones automáticas, API y modelos— se
levanta con un único comando, y se verificó de punta a punta con fotografías
reales dentro del contenedor.

## 12. Base de datos de usuarios y privacidad (21-jul-2026)

Con la incorporación de una aplicación con frontend, se agregó la capa de datos
de usuario. Se distinguen **dos almacenes de datos con propósitos opuestos**:

- **Catálogo de medicamentos** (dataset maestro): read-only, se carga en memoria.
- **Datos de usuario**: read-write, relacional, en **PostgreSQL** (SQLAlchemy).

Modelo de datos (cuatro entidades): `usuarios` (cuenta y credenciales),
`preferencias` (accesibilidad: velocidad de voz, idioma, tamaño de texto),
`historial` (medicamentos identificados) y `guardados` ("mis medicamentos").
Autenticación por token JWT; las contraseñas se almacenan solo como hash bcrypt.

### Decisión de privacidad (dato de salud sensible)

Los medicamentos que consume una persona son **datos de salud**, categoría
"sensible" según la **Ley 25.326 de Protección de Datos Personales** de Argentina.
En consecuencia se aplicó **minimización de datos**, reflejada directamente en el
esquema de la base:

- **No se almacenan las imágenes** de los envases capturados.
- **No se almacena el texto crudo del OCR.**
- Solo se persiste el **resultado estructurado mínimo** (marca, principio activo,
  dosis) necesario para las funciones de historial y medicamentos guardados.

No existe ninguna columna para imágenes ni para texto OCR: la decisión es
estructural, no una convención que pueda incumplirse por accidente. La imagen se
procesa en memoria durante la identificación y se descarta al terminar el request.

### Diseño centrado en el usuario objetivo

La identificación (`POST /identificar`) **funciona con o sin sesión**: si el
request trae un token válido, el resultado se guarda en el historial; si no, la
identificación funciona igual de forma anónima. Esta decisión evita que el login
sea una barrera de entrada para el uso principal de la app (escanear y escuchar),
crítico para un usuario con discapacidad visual.

La API expone doce endpoints: identificación, salud, registro/login, y la gestión
de perfil, preferencias, historial y guardados. El aislamiento entre usuarios
está garantizado (cada usuario solo accede a sus propios datos), verificado con
pruebas de extremo a extremo.

---

## 13. Evaluación a escala, metodología dev/test y análisis del cuello de botella (23-jul-2026)

El conjunto de evaluación se amplió a **94 cajas reales** de decenas de
laboratorios, todas las formas farmacéuticas, compuestos de hasta cuatro
principios activos, casos de registro desactualizado (Taural figura hoy como
famotidina pero el envase dice ranitidina) y productos que no son medicamentos
(un limpiador de prótesis dentales y una emulsión cosmética, como controles
negativos).

**Metodología (prevención de sobreajuste)**: para que las métricas sigan siendo
honestas al ajustar el sistema, las fotos se particionaron en un conjunto de
**desarrollo** (66 cajas, sobre el que se analizan errores y se ajusta) y uno de
**prueba** (28 cajas, apartadas y no utilizadas para ajustar). Un ajuste solo se
considera válido si mejora en ambos conjuntos, no solo en el de desarrollo.

**Diagnóstico del cuello de botella (la marca)**: el análisis foto por foto
mostró que la droga (89–100 % de exactitud) y la dosis (100 %) rinden a nivel de
producción, mientras que la marca concentra los fallos. Estos se clasificaron en
cuatro categorías, de las cuales **solo una justifica ajustar el modelo**:

1. **Errores generales corregibles**: nombres de laboratorio ("Raffo", "Lazar",
   "Montpellier") y palabras genéricas del envase ("para", "gotas") aceptados
   como marca.
2. **Lagunas del registro oficial**: medicamentos no presentes en el maestro.
3. **Límite del OCR**: la marca se imprime como logotipo estilizado que Tesseract
   no logra leer (en varios casos devolvió "Suspensión oral" o basura en lugar de
   la marca). No es una falla del clasificador: no se puede identificar lo que el
   OCR nunca capturó.
4. **Productos que no son medicamentos**: rechazarlos es el comportamiento
   correcto.

**Ajuste incorporado** (categoría 1, verificado que generaliza a desarrollo y
prueba): se añadió al pipeline un vocabulario de laboratorios y de palabras
genéricas del envase, que se descartan al reconocer la marca. Con ello, las
lecturas donde el OCR capturaba el laboratorio en lugar de la marca pasan a
rechazarse en vez de aceptarse incorrectamente.

**Doble métrica de la marca**: se introdujo, junto a la exactitud estricta
(nombre comercial completo), una métrica de **núcleo** que considera acierto
cuando el sistema lee la marca principal aunque omita un sufijo ("Betnovate" de
"Betnovate N"): para un usuario, escuchar la marca principal ya identifica el
producto. La brecha entre ambas métricas cuantifica cuánto penaliza la exigencia
del nombre exacto.

**Resultados (con preprocesamiento, umbral 0,70)**:

| Conjunto | Marca (estricta / núcleo) | Droga | Dosis |
|---|---|---|---|
| Desarrollo (66 fotos) | 60 % / 88 % | 89 % | 100 % |
| Prueba (28 fotos) | 46 % / 77 % | 100 % | 100 % |

Aporte del preprocesamiento (global): la exactitud estricta de marca sube de
43 % (sin OpenCV) a 55 % (con OpenCV), y la de droga de 85 % a 92 %, cuantificando
el valor de la etapa de preprocesamiento de imagen. La mejora del ajuste de
laboratorios se verificó en ambos conjuntos (desarrollo y prueba), confirmando
que generaliza y no memoriza el conjunto de evaluación.

Lecturas para la tesis: (a) la droga y la dosis son confiables; (b) la marca, en
su métrica de núcleo, es sustancialmente mejor que lo que sugiere la exactitud
estricta; (c) su principal limitación es la lectura del logotipo por el OCR, no
el modelo de clasificación; (d) la evaluación con partición dev/test respalda que
las mejoras generalizan y no son memorización del conjunto.

---

## 14. Comparación de motores OCR y adopción de EasyOCR (jul–ago 2026)

Para atacar el cuello de botella de la marca (logotipos estilizados que el OCR
clásico no lee), se comparó **Tesseract** contra **EasyOCR** — un motor de OCR
basado en redes neuronales, de ejecución local (no requiere servicios en la
nube). Se descartó PaddleOCR por no tener distribución compatible con el entorno.
La comparación se hizo sobre las mismas 94 fotos y el mismo pipeline de
identificación, cambiando únicamente el motor de lectura, con la partición
dev/test para verificar generalización.

**Resultados (94 fotos):**

| Métrica | Tesseract | EasyOCR |
|---|---|---|
| Marca — cobertura | 40 % | 59 % |
| Marca — exactitud núcleo | 84 % | 89 % |
| Droga — cobertura | 41 % | 58 % |
| Dosis — cobertura | 26 % | 41 % |
| Identificación completa | 8,6 % | 17 % |

La mejora se concentra en la **cobertura**: EasyOCR lee marcas y textos que
Tesseract no lograba capturar (en particular los logotipos), mientras mantiene
la exactitud alta. La tasa de identificación completa se duplicó. La ventaja se
verificó en desarrollo y en prueba, confirmando que no depende de la partición.
Un hallazgo relevante: EasyOCR rinde mejor **sin** el preprocesamiento
(recibiendo la foto a color), a diferencia de Tesseract; y la mejora se obtuvo
ejecutando en CPU, sin GPU (la GPU solo afectaría la velocidad, no la calidad).

Se adoptó **EasyOCR sin preprocesamiento** como motor de producción: la API pasó
a usarlo y el contenedor Docker se actualizó para incluirlo (con el modelo en
español pre-descargado durante el build, de modo que no requiere internet en
ejecución). El clasificador de léxico se mantiene sin cambios: OCR y clasificador
son complementarios (el primero lee, el segundo reconoce y corrige contra el
vocabulario cerrado), y con una lectura más limpia el clasificador rinde mejor.
Tesseract permanece en el código para reproducir la comparación (notebook 07).

---

## 15. Análisis de error por etapa y calibración de umbrales (ago 2026)

### Antecedente: selección de candidata por validación léxica

Al procesar una caja, el CRF no propone una sola entidad por campo sino varias:
la marca real y, habitualmente, algún fragmento de leyenda del envase. El
pipeline tomaba la de mayor confianza del CRF y recién entonces la validaba
contra el léxico, de modo que una candidata correcta podía descartarse antes de
ser evaluada. El caso que lo evidenció fue una caja de ALPLAX, donde el CRF
prefería el fragmento "PSI IV" (confianza 0,96) sobre "ALPLAX 0,5" (0,77), y
ALPLAX —que el clasificador de léxico valida con 0,97— nunca llegaba a
considerarse.

Se modificó la selección para evaluar **todas** las candidatas propuestas y
conservar la de mayor confianza final. El criterio conservador no cambia (la
confianza sigue siendo el mínimo entre la del CRF y la del clasificador); cambia
únicamente el orden en que se examinan. El efecto sobre las 94 fotos fue un
aumento de cobertura en marca (58,5 % a 63,8 %) y droga (58,1 % a 65,6 %), con
la identificación completa pasando de 17,2 % a 20,7 %, a costa de una caída leve
de exactitud (marca núcleo de 89,1 % a 85,0 %).

### Motivación: el sistema rechaza más de lo que se equivoca

Las métricas acumuladas mostraban un patrón consistente: exactitud alta (85–92 %)
junto con cobertura baja (43–66 %). Expresado en términos del usuario, el sistema
callaba entre cuatro y diecisiete veces más de lo que se equivocaba. El margen de
mejora estaba, por lo tanto, en los rechazos y no en los errores.

Se planteó inicialmente flexibilizar la validación contra el dataset maestro:
aceptar la lectura sin verificarla cuando los tres campos superasen el umbral,
bajo la hipótesis de que el registro rechazaba lecturas correctas de
medicamentos no incorporados al maestro. La verificación de esa hipótesis
produjo un resultado relevante para el diseño: ante palabras ausentes del
vocabulario cerrado, el clasificador de léxico **no asigna una clase incorrecta
con confianza alta, sino que su confianza se desploma** (marcas reales como
TOLVAR, LOTEMAX o RELPAX obtienen confianzas de 0,09 a 0,14 sobre la clase más
próxima). Es una propiedad deseable —el umbral basta para impedir la sustitución
silenciosa de una marca por otra— pero implica que, para un medicamento ausente
del registro, la confianza nunca alcanza el umbral y la regla propuesta no
llegaría a activarse. El vínculo con el maestro que limita la cobertura no es la
validación cruzada de la dosis, sino el vocabulario cerrado del clasificador.

### Metodología: caché de lectura y diagnóstico por etapa

Las métricas agregadas de cobertura no indican **en qué punto** del pipeline se
pierde cada lectura, y cada etapa admite soluciones distintas. Se construyó por
ello un procedimiento de análisis de error (notebook `08_analisis_error`) con dos
componentes.

El primero es un **caché de la lectura óptica**: el texto que el motor OCR extrae
de cada una de las 94 fotos se almacena en disco. Como el OCR es la etapa costosa
del pipeline, disponer de su salida permite ejecutar cualquier experimento
posterior sobre el etiquetado, el reconocimiento léxico, los umbrales o las
reglas de validación sin volver a procesar las imágenes, reduciendo el ciclo de
experimentación de minutos a segundos.

El segundo es la **atribución de cada pérdida a una etapa**, evaluadas en cadena:
lectura óptica, etiquetado del CRF, reconocimiento léxico, umbral de confianza y
reglas de validación. Determinar si el OCR leyó una palabra exige tolerar el daño
que el propio OCR introduce; se empleó para ello una comparación por similitud de
caracteres **exclusivamente como instrumento de medición**, sin intervención
alguna en las decisiones del pipeline, que continúa sin utilizar coincidencia
aproximada.

### Resultados

**Distribución de las pérdidas por etapa** (94 fotos, umbral 0,70):

| Etapa | Marca (n=94) | Droga (n=93) | Dosis (n=58) |
|---|---|---|---|
| Correcto | 54 % | 59 % | 40 % |
| Incorrecto | 10 % | 6 % | 3 % |
| Lectura óptica | 12 % | 11 % | **29 %** |
| Etiquetado (CRF) | 11 % | 10 % | 0 % |
| Reconocimiento léxico | 7 % | **12 %** | 0 % |
| Umbral de confianza | 6 % | 2 % | 0 % |
| Reglas de validación | 0 % | 0 % | **28 %** |

Los tres campos presentan diagnósticos distintos, lo que confirma que un
tratamiento uniforme no es adecuado:

- La **dosis** no registra ninguna pérdida en el etiquetado, el reconocimiento ni
  el umbral. El modelo la interpreta correctamente siempre que la lectura óptica
  la capture; la totalidad de sus pérdidas se reparte entre lo que el OCR no lee
  (29 %) y lo que las reglas de validación rechazan (28 %). Las dieciséis
  lecturas rechazadas por validación resultaron todas correctas: corresponden a
  presentaciones ausentes del registro (Tafirol Forte 650 mg, Relpax 40 mg,
  Raquiferol 25.000 UI, entre otras), no a errores de lectura.
- La **marca** distribuye sus pérdidas de manera pareja entre las cuatro etapas,
  lo que explica la resistencia del problema a las intervenciones puntuales
  ensayadas previamente: no existe una causa dominante sobre la que actuar.
- La **droga** concentra su mayor pérdida en el reconocimiento léxico (12 %), por
  encima de la lectura óptica y del etiquetado, lo que señala la ampliación del
  dataset maestro como la intervención de mayor rendimiento para ese campo.

**Calibración del umbral.** El valor 0,70 se había fijado al construir el
pipeline, antes de disponer de fotografías reales, y se aplicaba por igual a los
tres campos pese a que las confianzas tienen naturaleza distinta (en marca y
droga intervienen dos modelos independientes; en la dosis, únicamente la marginal
del CRF). El barrido del umbral entre 0,30 y 0,95 mostró que 0,50 aumenta la
cobertura de marca de 64 % a 73 % con un punto de exactitud de diferencia. La
verificación en las particiones de desarrollo y prueba se realizó sobre el número
absoluto de marcas correctamente comunicadas, métrica menos sensible al tamaño
reducido del conjunto de prueba: 36 a 41 en desarrollo y 15 a 17 en prueba. La
mejora se sostiene en ambas particiones. La curva de la dosis, en cambio, se
mantiene plana en todo el rango, coherente con la ausencia de pérdidas atribuidas
al umbral en ese campo.

### Decisiones de diseño

La validación contra el registro oficial pasa de operar como **veto** a operar
como **señal de certeza**, con tres niveles de respuesta: lectura verificada
(supera el umbral y la dosis figura en el registro), lectura no verificada
(supera el umbral pero la dosis no consta en el registro, y se comunica
advirtiendo esa condición) y lectura insuficiente. El fundamento es que rechazar
una lectura correcta y comunicarla acompañada de su grado de certeza no son
equivalentes desde el punto de vista del usuario: la segunda opción preserva la
información sin atribuirle una garantía que el sistema no puede ofrecer.

Se descartó la variante de suprimir la validación cuando los tres campos superan
el umbral. La dosis dispone de una sola comprobación de confianza —la marginal
del CRF, que estima si el fragmento *es* una dosis, no si sus dígitos se leyeron
correctamente— frente a las dos de marca y droga; la validación cruzada cumple
la función de segunda comprobación, y su supresión reabriría el escenario que
motivó su incorporación (sección 7).

Ante una lectura insuficiente se adopta la **comunicación de información
parcial** en lugar de solicitar una nueva captura completa: exigir los tres
campos simultáneamente resultaría más restrictivo que el comportamiento actual,
y para el caso de uso principal —identificar qué medicamento se está por tomar—
el principio activo y la dosis suelen ser suficientes. Como línea de trabajo
posterior se establece la **captura múltiple**: combinar dos o tres tomas
conservando la mejor lectura de cada campo. El barrido de umbrales situó el
techo de identificación completa en 24 %, lo que indica que la limitación no está
en la lectura de los campos sino en que rara vez se leen los tres correctamente
en una misma fotografía.

---

## 16. La validación del registro: de veto a señal de certeza (ago 2026)

### El planteo y su corrección

Las reglas de la sección 7 exigían que la dosis leída figurara entre las
registradas para el medicamento identificado. La objeción era razonable: si el
registro disponible no contiene una presentación, una lectura correcta se
descarta. Se planteó entonces aceptar las tres lecturas sin verificarlas cuando
todas superasen el umbral.

La verificación de la hipótesis produjo un resultado que reorientó el trabajo.
Se comprobó que, ante palabras ausentes del vocabulario cerrado, el clasificador
de léxico **no asigna una clase incorrecta con confianza alta: su confianza se
desploma**. Marcas reales no incorporadas al registro obtienen valores de 0,09 a
0,14 sobre la clase más próxima. Es una propiedad deseable —el umbral impide por
sí solo la sustitución silenciosa de una marca por otra— pero implica que, para
un medicamento ausente del registro, la confianza nunca alcanza el umbral y la
regla propuesta no llegaría a activarse. El vínculo con el registro que limita la
cobertura no es la validación de la dosis, sino el vocabulario del clasificador.

El cruce con la verdad de referencia cuantificó el problema real: de 58 dosis
correctas, 16 se rechazaban por no figurar en el registro, y las 16 eran lecturas
válidas de presentaciones existentes (Tafirol Forte 650 mg, Relpax 40 mg,
Raquiferol 25.000 UI, entre otras). El Vademécum 2018 y los listados de PAMI
tienen ausencias, y no poder confirmar un dato no equivale a que el dato sea
falso.

### La distinción entre las dos reglas

Las dos reglas incorporadas en la sección 7 tenían fuerza distinta, y la
evidencia permitió separarlas:

- **Coherencia** (la dosis solo se informa si hay marca o principio activo
  aceptado): se mantiene como **veto**. Una dosis huérfana es inútil y peligrosa;
  fue el escenario del "3 %" leído de un elemento gráfico.
- **Presencia en el registro**: pasa a operar como **grado de certeza**. La
  lectura se comunica advirtiendo que no pudo confirmarse, en lugar de
  descartarse.

La respuesta incorpora en consecuencia dos ejes independientes: cuánto se pudo
leer y con cuánta certeza. Un campo puede estar completo y no verificado a la
vez. Se distinguen también las **alertas** (falta un dato, corresponde repetir la
captura) de las **advertencias** (el dato está, con reservas), porque piden
acciones opuestas al usuario.

Resultado: la cobertura de dosis pasó de 41 % a 60 % y su exactitud de 96 % a
97 %. De las 35 lecturas aceptadas, 11 quedaron sin verificar y **las 11 eran
correctas**.

### Plausibilidad farmacéutica

Suprimir el veto reabría el escenario de la sección 7: un "3 %" leído del diseño
del envase volvía a comunicarse, con advertencia. Recuperar esa defensa exigía
una vía que no dependiera de que la dosis exacta estuviera registrada. Se
incorporaron tres comprobaciones, esta vez con carácter de veto —una dosis
imposible no es "no verificable", es incorrecta—:

1. **Rango por unidad**, independiente del registro, con extremos tomados de
   medicamentos reales (etinilestradiol 0,03 mg; vitamina D 100.000 UI).
2. **Familia de la unidad** registrada para el medicamento. La comparación se
   hace por magnitud (masa, porcentaje, actividad, volumen) y no por símbolo:
   exigir el símbolo exacto descartaba lecturas correctas, como una vitamina B12
   leída en miligramos cuando el registro la consigna en microgramos.
3. **Coherencia con la forma farmacéutica impresa en el envase**: un comprimido
   o una cápsula nunca se dosifican en porcentaje.

La tercera comprobación resultó indispensable, y por una razón instructiva: la
segunda no puede descartar el "3 %" de un ibuprofeno, porque el ibuprofeno **sí**
se comercializa en porcentaje (las suspensiones pediátricas al 4 %). El elemento
que distingue "comprimidos 600 mg" de "suspensión 4 %" no es el principio activo
sino la forma farmacéutica, que el propio envase declara y el motor OCR captura
en 74 de las 94 fotografías.

Una cuarta comprobación surgió al revisar los rechazos: una forma tópica o
líquida no expresa su dosis en gramos o mililitros absolutos —esa cifra suelta es
el contenido del envase, no la concentración—, de modo que "Crema Rectal 20 g"
dejó de comunicarse como si 20 g fuera la dosis del medicamento.

---

## 17. Comunicación de información parcial (ago 2026)

El sistema rechazaba entre cuatro y diecisiete veces más lecturas de las que
erraba. Con el criterio de exigir los tres campos, el usuario obtenía una
respuesta útil en el 21 % de las capturas; en el resto recibía únicamente una
solicitud de repetir la fotografía, aun cuando el sistema hubiera leído
correctamente dos de los tres datos.

Se incorporó por ello un indicador de **nivel de lectura** (completo, parcial o
insuficiente) y un **mensaje** listo para ser verbalizado, que combina los datos
obtenidos, las salvedades correspondientes y lo que falta. Sobre las 94
fotografías, la distribución resultante es de 20 lecturas completas, 62 parciales
y 12 insuficientes: **el usuario recibe información útil en el 86 % de los
casos**, frente al 21 % anterior.

La decisión de que el mensaje se componga en el servidor y no en la aplicación
tiene dos fundamentos. El primero es que en esta aplicación el mensaje hablado
*es* el producto: no existe una interfaz visual donde distribuir los datos, de
modo que delegar la frase equivale a delegar el resultado. El segundo es de
seguridad: la salvedad de que una dosis no pudo confirmarse viaja unida al dato
en lugar de constituir un paso adicional que el cliente deba recordar
reproducir; un olvido en ese punto sería silencioso y comunicaría como confirmado
un dato que no lo está. Los campos estructurados se siguen exponiendo, de modo
que la aplicación conserva la libertad de componer de otro modo.

La composición es determinística. El valor de la dosis se inserta tal como quedó
validado y no se reescribe en ningún caso; lo único que se transforma es la
unidad, que se expande a su forma hablada porque un lector de pantalla pronuncia
"mg" como dos letras sueltas.

---

## 18. Combinación de varias capturas (ago 2026)

El barrido de umbrales situó el techo de identificación completa en 24 % con
captura única: la limitación no es que los campos no se lean, sino que rara vez
se leen los tres en la misma fotografía —el nombre comercial suele ser legible de
frente y la fórmula en un lateral—. La respuesta natural es combinar varias
tomas del mismo envase conservando la mejor lectura de cada campo.

La implementación acepta hasta tres imágenes en una misma consulta, de forma
compatible con el uso anterior: enviar una sola fotografía se comporta
exactamente igual que antes.

La combinación introduce dos riesgos que no existen con captura única, ambos
detectados durante las pruebas y no anticipados en el diseño:

1. **El nombre comercial de un envase junto al principio activo de otro** produce
   un medicamento inexistente en el que cada dato, por separado, parece correcto.
   Se contrasta por ello la combinación resultante contra el registro. La
   comparación debe hacerse por palabras y no por cadena completa: el envase
   imprime "dexketoprofeno trometamina" donde el registro consigna
   "dexketoprofeno", y exigir igualdad literal señalaba como incompatible una
   lectura correcta.
2. **Dos envases distintos cuyo resultado combinado sí es coherente**: el sistema
   devolvía uno de los dos medicamentos correctamente, pero descartaba el otro
   sin informarlo. Se verifica en consecuencia que todas las tomas nombren una
   única marca, comparando también por palabras, de modo que "MUPAX" y "MUPAX
   CREMA" se reconozcan como el mismo envase.

Ante incoherencia el sistema no combina: informa la captura más completa y
advierte que las fotografías parecen corresponder a envases distintos.

La dosis se revalida siempre contra la marca y el principio activo resultantes.
Es imprescindible: una dosis aceptada en su propia fotografía lo fue contra un
medicamento que puede no ser el que finalmente prevalece, y una dosis correcta
para un medicamento es incorrecta para otro.

---

## 19. Calibración del simulador de errores de OCR: un experimento sin resultado favorable (ago 2026)

El CRF y el clasificador de léxico no se entrenan con fotografías, sino con texto
sintético corrompido para imitar la salida de un OCR. El simulador se escribió
cuando el motor era Tesseract y reproduce sus confusiones características: una
letra leída como el dígito de forma semejante. Al adoptarse un motor neuronal esa
correspondencia dejó de estar verificada.

La medición sobre las 94 fotografías fue concluyente: el motor en uso produjo
**cero** confusiones letra-dígito y **treinta y una** letra-letra. El simulador
destinaba el 45 % de su presupuesto de corrupción a un tipo de error que el motor
no comete. Los dos modos reales resultaron ser la confusión entre letras de trazo
semejante y, sobre todo, la contaminación del borde de la palabra con restos del
token vecino, que no altera el término por dentro.

Se recalibró el simulador en consecuencia y se reentrenaron ambos modelos. **El
resultado fue desfavorable**: sobre las mismas fotografías, los modelos
reentrenados obtuvieron 142 aciertos frente a los 147 de los originales, y
ninguna combinación mixta mejoró la referencia. Más relevante que el número fue
el modo de falla: el clasificador, entrenado para tolerar caracteres adheridos,
se volvió permisivo y pasó a aceptar como nombre comercial términos que antes
descartaba, comunicando en algunos casos un principio activo en lugar de la
marca. Ganó cobertura a costa de precisión, que es el intercambio opuesto al que
el sistema debe privilegiar.

Se revirtieron los modelos. El diagnóstico conserva valor —documenta que el
simulador está desalineado con el motor en uso— pero la calibración disponible no
alcanzó para aprovecharlo. La explicación más probable es la que se anticipó
antes de intentarlo: cuarenta y tres palabras dañadas bastan para establecer qué
tipo de error comete el motor, pero no para estimar la frecuencia de cada
confusión. Una calibración fiable requiere un conjunto de fotografías
considerablemente mayor.

---

## 20. Ajustes derivados del uso de la aplicación (ago 2026)

La prueba del circuito completo con la aplicación, registrando el texto que
entrega el motor OCR en cada consulta, expuso tres limitaciones que la evaluación
sobre el conjunto de fotografías no había hecho evidentes.

**El símbolo de marca registrada.** El motor lee el círculo con la "R" adyacente
al nombre comercial como un signo de interrogación. El clasificador de léxico
descartaba ese símbolo y reconocía la marca sin dificultad, pero el CRF —que
recibía el token íntegro— reducía su confianza de 1,00 a 0,44, por debajo del
umbral. Como la confianza final es el mínimo de ambas, la marca se perdía aunque
un modelo la hubiera identificado correctamente. El pipeline depuraba la
puntuación antes del clasificador pero no antes del CRF; corregida esa asimetría,
la lectura se recupera.

**Cifras enteramente mal leídas.** La normalización determinística de la dosis
aplicaba sus sustituciones únicamente a los términos que ya contenían algún
dígito, de modo que una cifra leída por completo como letra quedaba fuera de
alcance —un envase de 4 mg leído "Amg" se descartaba—. La sustitución se extendió
al prefijo cuando el término termina en una unidad reconocida, nunca a la unidad
misma: alterarla convertiría "mg" en una secuencia sin sentido y arruinaría
lecturas correctas.

**La dosis impresa sin unidad.** Numerosos envases argentinos imprimen la
concentración como parte del nombre comercial y sin la unidad: "Losacor 50" es
losartán 50 mg, pero la caja no escribe "mg" en ninguna parte. Son 448 de los
5.946 medicamentos del registro. La normalización rechazaba correctamente un
número suelto, ya que un número sin unidad no es una dosis.

La solución no consiste en suponer la unidad sino en **recuperarla del registro
oficial**: si el número aparece junto al nombre comercial y el registro consigna
esa cifra como dosis de esa marca, la unidad se toma de allí. La verificación
sigue siendo la que decide; lo único que cambia es el origen de la unidad. Tres
restricciones acotan el alcance: la regla solo actúa cuando no se encontró
ninguna dosis en el texto —nunca sustituye ni elude una lectura rechazada—, el
número debe estar contiguo al nombre comercial —lo que excluye la cantidad de
comprimidos y las fechas de vencimiento— y se descarta si la cifra admite más de
una unidad en el registro.

### Una corrección en la verdad de referencia

El análisis de este último ajuste reveló un sesgo en el etiquetado. La convención
adoptada —dosis vacía cuando el envase no imprime la concentración— dejaba fuera
precisamente a los medicamentos que la imprimen embebida en el nombre. Dos casos
resultaron ser aciertos contabilizados como errores: un envase que declara
"ALERCAS 120", registrado como fexofenadina 120 mg, y otro que imprime
"Propilenglicol 0,3 %". Ambas etiquetas se corrigieron.

Para descartar que la corrección hubiera sido selectiva —revisar solo las
etiquetas donde el sistema resulta tener razón infla el resultado—, se examinaron
las 34 fotografías con dosis vacía aplicando el mismo criterio con independencia
de la respuesta del sistema. No se encontraron otras etiquetas que corregir: los
dos únicos casos con cifras reconocibles por el registro correspondían al peso
del envase y a un número que forma parte del nombre comercial, y en ambos el
sistema se abstiene correctamente.

### Resultados acumulados

Distribución de las lecturas sobre las 94 fotografías, comparando el estado
previo a estas iteraciones con el actual:

| Campo | Correctas | Incorrectas | Lectura óptica | Etiquetado | Léxico | Umbral | Validación |
|---|---|---|---|---|---|---|---|
| Marca | 51 → **58** | 9 → 10 | 11 → 10 | 10 → 10 | 7 → 5 | 6 → **1** | 0 |
| Droga | 55 → **56** | 6 → 7 | 10 → 10 | 9 → 8 | 11 → 11 | 2 → **1** | 0 |
| Dosis | 23 → **45** | 2 → **0** | 17 → **11** | 0 | 0 | 0 | 16 → **4** |

La dosis prácticamente duplicó sus lecturas correctas y **eliminó por completo
las incorrectas**. Las pérdidas atribuidas a las reglas de validación cayeron de
16 a 4, y las atribuidas a la lectura óptica de 17 a 11: seis dosis que el motor
no entregaba se recuperan ahora desde el registro. Su exactitud es del 100 % con
una cobertura del 75 %.

En el nombre comercial, las pérdidas por umbral pasaron de 6 a 1: la decisión por
confianza dejó de ser un factor limitante, y lo que resta corresponde a
fotografías donde el motor no entrega el texto o el etiquetado no lo señala.

---

## 21. Validación sobre envases no vistos (16-ago-2026)

Todas las cifras anteriores se obtuvieron sobre las 94 fotografías con las que se
ajustó el sistema. La partición entre desarrollo y prueba mitigaba el problema
sin eliminarlo: la partición de prueba se consultó en cada iteración para
comprobar que los cambios generalizaran, y un conjunto que se consulta
repetidamente deja de ser independiente.

Para responder si el sistema funciona con un envase que nunca vio se reservó un
conjunto nuevo, con un protocolo explícito: las fotografías se tomaron y se
etiquetaron antes de ejecutar el sistema sobre ellas, la medición se realizó una
única vez con el código congelado —queda constancia del commit evaluado— y no se
ajustó ninguna regla después de ver los resultados.

El conjunto reunió 27 fotografías. Tres correspondían a dispositivos de medición
de glucosa y no a medicamentos, lo que dejó 24 envases; 19 de ellos de marcas
ausentes por completo del desarrollo.

| Campo | Desarrollo | Envases no vistos |
|-------|------------|-------------------|
| Marca (núcleo) | 85 % | 82 % |
| Principio activo (exactitud) | 91 % | 75 % |
| Dosis (cobertura / exactitud) | 74 % / 100 % | 83 % / 100 % |

La dosis no solo conservó la exactitud perfecta sino que ganó cobertura, y la
marca cayó apenas tres puntos. La identificación completa alcanzó el 39 % de los
envases, por encima del valor de desarrollo. La caída real se concentró en el
principio activo, con cinco lecturas incorrectas sobre veinte. Su análisis separa
dos tipos de error. Unos son genuinos: el nombre de un laboratorio no incluido en
la lista de exclusiones tomado como principio activo, una palabra genérica del
envase ("ácido") o la denominación de la forma farmacéutica ("caramelos"). Otros
son artefactos de etiquetado, en los que el sistema comunicó una forma del
principio activo distinta de la registrada en la verdad de referencia ("metformina
clorhidrato" frente a "metformina").

Ninguno se corrigió. Ajustar el sistema mirando este conjunto lo habría
invalidado como medida de generalización; su corrección requiere incorporar estos
envases al desarrollo y reservar otros nuevos para la siguiente validación.

Este resultado es el que corresponde citar como medida del desempeño ante
envases desconocidos. Cabe registrar, además, que entre el inicio de la rama de
validación flexible y esta medición el modelo no cambió: el CRF y el clasificador
son los mismos. Lo que mejoró fue el pipeline que los rodea. Sobre las mismas 94
fotografías, los aciertos de marca pasaron de 51 a 58, los de dosis de 23 a 45
con las dosis incorrectas reducidas de 2 a 0, y la proporción de escaneos que le
comunican algo útil a la persona subió del 21 % al 86 %.

## 22. Rediseño de la base de datos: PostgreSQL y migraciones versionadas (16-ago-2026)

La primera versión de la base (sección 12) cumplía su función, pero su revisión
reveló cuatro problemas. El resultado de cada identificación se aplastaba en tres
columnas de texto y un indicador, y se perdían la confianza de cada campo y su
verificación contra el registro, justo los datos que el sistema produce con más
cuidado. Las tablas se creaban automáticamente al arrancar, un mecanismo que crea
tablas nuevas pero nunca modifica las existentes, y que lo hace sin aviso. El
borrado en cascada vivía solo en la capa de la aplicación. Y el desarrollo usaba
un motor distinto del de producción.

Se adoptó **PostgreSQL** como único motor, en desarrollo y en producción. Sostener
dos motores obliga a programar contra el mínimo común entre ambos y oculta
diferencias reales de comportamiento —tipos, restricciones, mayúsculas— hasta el
despliegue.

El resultado de una identificación se descompuso en una fila por campo, con su
valor, su confianza y su verificación. Modelarlo como filas y no como columnas
permite consultar métricas por campo de forma directa y sumar un campo nuevo sin
alterar el esquema.

El esquema pasó a versionarse con **Alembic**: cada cambio de estructura queda
registrado en una migración con sus operaciones de aplicación y de reversión. Al
arrancar, la aplicación ya no crea tablas: comprueba que la base esté al día y,
si no lo está, se detiene con un mensaje que indica cómo migrarla, en lugar de
fallar en la primera solicitud.

Las reglas de integridad se trasladaron a la propia base, para que se cumplan aun
cuando un dato se escriba por fuera de la aplicación: el correo electrónico
siempre en minúsculas (sin esto, dos cuentas podían diferir solo en una
mayúscula), conjuntos cerrados de valores mediante restricciones de verificación,
la confianza acotada entre 0 y 1, y el borrado en cascada definido en las claves
foráneas. Esto último es lo que garantiza el derecho de supresión de la Ley
25.326: al eliminar una cuenta desaparece todo lo asociado, sin depender de que
el código lo recuerde.

El diseño se depuró en los días siguientes con un mismo criterio: lo que no
responde a un requerimiento no se guarda. Se eliminaron las preferencias de
accesibilidad, que la aplicación puede sostener en el propio dispositivo, y la
tabla de medicamentos guardados (sección 23). También se retiró de la base el
catálogo de medicamentos, que llegó a cargarse como tabla. El catálogo se consulta
decenas de veces por cada fotografía —una por cada palabra candidata—; resuelto en
memoria, cada consulta toma microsegundos, y llevarlo a la base habría sumado
latencia y una segunda copia del mismo dato que mantener sincronizada. Se
conservó una única fuente de verdad, el archivo maestro, y la base quedó
reservada a los datos que genera la persona usuaria.

## 23. La base de datos en el flujo real (16-ago-2026)

Hasta esta iteración la base de datos existía y estaba verificada, pero el uso
cotidiano del sistema no pasaba por ella: las pruebas con la aplicación se
seguían diagnosticando con un registro auxiliar en disco, y las identificaciones
no quedaban asociadas a ninguna cuenta. Con la integración del frontend en marcha
correspondía poner la base en servicio y ejercitar el recorrido completo
—registro, inicio de sesión, identificación autenticada, consulta del
historial— contra el motor real.

### Dos registros con propósitos distintos

El sistema conserva dos formas de registro que conviene no confundir, porque
responden a necesidades opuestas.

La **base de datos** guarda lo que le pertenece a la persona usuaria: sus
identificaciones anteriores. En esta iteración guardaba el resultado
estructurado y nada más: no existía columna alguna para la imagen ni para el
texto entregado por el motor óptico. La imagen sigue sin poder guardarse, de modo
que esa protección es estructural; el texto se guardó durante un tiempo para
diagnosticar los errores reportados y luego se dejó de guardar (sección 24).

El **registro de diagnóstico** en disco, en cambio, conserva el texto crudo del
motor óptico junto al resultado, y es la herramienta con la que se ajusta el
sistema: cuando un envase no se identifica, la explicación casi siempre está en
lo que el motor entregó. Permanece desactivado salvo que se lo habilite de forma
explícita, y debe retirarse antes de cualquier despliegue real.

Los dos registros funcionan de manera independiente. La decisión de conservarlos
separados obedece a que persiguen fines distintos: uno es un dato del usuario, el
otro es instrumental al desarrollo y tiene fecha de vencimiento.

### Un modo de ejecución sin escritura

Probar con fotografías de ensayo deja registros que no corresponden a un uso
real y contaminan tanto el historial como cualquier medición posterior. Se
incorporó por eso un modo de ejecución en el que la aplicación **no escribe nada
en la base**: la identificación responde exactamente igual, y los recorridos que
carecen de sentido sin base —cuentas e historial— responden con el código de
estado que corresponde a un servicio no disponible, informando el motivo.

El modo no requiere que el motor de base de datos esté siquiera levantado, lo que
permite ejecutar el backend en un equipo sin instalación de PostgreSQL, por
ejemplo para una demostración. El estado en que corre el servicio se publica en
el recorrido de salud, de manera que la aplicación puede consultarlo al iniciar y
adaptar lo que ofrece.

### Robustez del guardado

El guardado de una identificación se aisló del resultado que se devuelve. Un
fallo al registrar el escaneo no puede costarle a la persona la identificación ya
realizada: la operación se revierte, se deja constancia del problema y la
respuesta se entrega igual. El criterio es coherente con el resto del sistema —el
dato que la persona necesita escuchar tiene prioridad sobre el registro
administrativo de que lo escuchó.

### Verificación

Se ejercitó el recorrido completo contra PostgreSQL: creación de cuenta, inicio
de sesión con el correo escrito en mayúsculas —que debe resolver a la misma
cuenta—, identificación autenticada de una fotografía real, comprobación por
consulta directa a la base de que el escaneo quedó registrado con una fila por
campo y su confianza, lectura del historial por la interfaz, combinación de dos
tomas registrando cuántas se usaron, y borrado de la cuenta con la eliminación en
cascada de todo lo asociado. En el modo sin escritura se repitieron las mismas
operaciones comprobando que los conteos de la base permanecían inalterados y que
el registro de diagnóstico sí continuaba funcionando.

### Una tabla que sobraba

La revisión del modelo a la luz de los requerimientos dejó ver que la tabla de
medicamentos guardados —la función "mis medicamentos"— no respondía a ningún
requerimiento del proyecto ni a ninguna pantalla de las diseñadas: se había
incorporado por analogía con lo que suelen ofrecer las aplicaciones, no por una
necesidad relevada. Se eliminó junto con sus tres recorridos de la interfaz.

La decisión merece registrarse porque el criterio vale más que el caso: en un
sistema que maneja datos de salud, cada tabla que se conserva sin uso es
superficie de exposición y obligación de custodia sin contrapartida. La función
puede reponerse más adelante si aparece el requerimiento que la justifique.

## 24. Reportes de error y métricas de uso real (17/18-ago-2026)

Las cifras de desempeño del sistema se miden en laboratorio, sobre envases con
verdad de referencia. Queda sin responder qué ocurre cuando lo usa una persona,
con su envase, su luz y su pulso. Esta iteración incorporó los dos instrumentos
para responderlo.

### El reporte de un escaneo incorrecto

La persona puede señalar que una identificación estuvo mal y en qué dato: la
marca, el principio activo, la dosis o todo. Es la única fuente de verdad de campo
que tiene el sistema, porque sobre una fotografía real no hay etiqueta salvo que
alguien la aporte. El dato señalado es un conjunto cerrado y no texto libre: dirige
el diagnóstico —marca y principio activo apuntan a los modelos, la dosis a las
reglas de validación— sin abrir la puerta a que la persona escriba datos de su
medicación. El reporte puede retirarse, porque uno falso ensucia la medición tanto
como uno que falta, y repetirlo no es un error.

### El texto del OCR pasa a guardarse

Un reporte sin el texto que leyó el motor óptico dice que la identificación falló,
pero no por qué. La evidencia de que ese texto es imprescindible era concreta: las
tres fallas detectadas en la primera prueba con la aplicación (sección 20) se
diagnosticaron leyendo exactamente ese texto. Se decidió entonces guardarlo junto
a cada escaneo, revirtiendo la decisión anterior con conocimiento de su costo: es
un dato de salud y puede incluir el nombre impreso del paciente. Lo acotan tres
medidas: solo se guarda cuando hay una sesión iniciada —la consulta anónima no
deja rastro—, la escritura en la base puede desactivarse por completo, y el
titular puede borrarlo todo con su cuenta. La imagen, en cambio, sigue sin poder
guardarse.

La decisión se revisó al cierre del desarrollo (oct 2026) y se revirtió: el texto
del OCR **dejó de guardarse**. Las medidas anteriores reducían el riesgo pero no
lo eliminaban, y se priorizó la minimización de datos sobre la capacidad de
diagnóstico. La columna se conserva siempre vacía para no alterar el contrato con
la aplicación; la función que registra un escaneo ya no recibe el texto, de modo
que no hay forma de pedirle que lo guarde, y una prueba automatizada verifica por
consulta directa a la base que ninguna fila lo contenga. El costo asumido es que
un reporte de error indica qué dato falló pero no permite reconstruir por qué.

### Métricas agregadas

Un recorrido nuevo de la interfaz agrega lo que la aplicación ya registra: la
proporción de escaneos completos, parciales e ilegibles, la cobertura y la
verificación por campo, cuántas fotografías hacen falta en promedio para una
identificación completa, y los reportes por campo. Solo devuelve agregados, sin
ninguna fila individual ni dato que identifique a una persona.

La tasa de reportes debe leerse con una advertencia metodológica: es una cota
inferior del error, no la tasa de error. Que un escaneo no esté reportado no
significa que fuera correcto; la persona puede no haberlo reportado o, siendo
ciega, no haberse enterado de que el dato era incorrecto. Sirve para priorizar qué
corregir, no para afirmar un porcentaje de acierto.

### Un estado resumido para la aplicación

La respuesta de la interfaz sumó un estado que combina los dos ejes del resultado
—cuánto se pudo leer y con cuánta certeza— en una sola clave: reconocido, sin
confirmar, incompleto o ilegible, con su rótulo. Así la aplicación elige cómo
presentar el resultado sin recombinar los ejes por su cuenta, y la redacción de lo
que se puede afirmar, que es la parte con riesgo sanitario, se mantiene en un solo
lugar.

## 25. Pruebas automatizadas de regresión (oct 2026)

A lo largo del desarrollo cada garantía de seguridad se verificó a mano en el
momento de incorporarla: el porcentaje imposible en un sólido oral, el contenido
del envase confundido con la dosis, la dosis sin marca ni droga, la combinación
de capturas de envases distintos, el aislamiento entre cuentas. Esas
verificaciones quedaban dispersas en cuadernos y en pruebas puntuales, y ninguna
volvía a ejecutarse después. En un sistema que se sigue ajustando, eso significa
que cualquier cambio posterior podía reabrir un caso ya cerrado sin que nada lo
advirtiera.

Se incorporó un conjunto de pruebas automatizadas que se ejecuta en pocos
segundos y cubre cuatro niveles:

1. **Reglas determinísticas de la dosis**: normalización, interpretación de
   cifras y unidades, y verbalización —con la comprobación explícita de que la
   expansión de la unidad nunca altera el número.
2. **Garantías de seguridad**, probadas tanto de forma aislada (con la marca y
   la droga fijadas, para no depender de la predicción del modelo de etiquetado)
   como sobre el pipeline completo con texto real de las fotografías. Cada caso
   corresponde a una falla documentada en las secciones anteriores.
3. **Regresión sobre las 94 fotografías** del conjunto de evaluación, a partir
   del texto ya extraído por el motor óptico. La prueba exige cero dosis
   incorrectas sin tolerancia alguna —es una garantía, no una métrica— y que
   ningún campo pierda aciertos ni sume errores respecto de la línea base vigente
   (marca 58, droga 56, dosis 45; el principio activo pasó luego a 57 por la
   corrección de convención de la sección 26). Su función no es evaluar: no reemplaza a los
   cuadernos de experimentación ni al conjunto reservado, y no debe usarse para
   ajustar el pipeline mirando qué fotografías fallan. Solo advierte cuando algo
   que funcionaba deja de hacerlo.
4. **Interfaz y base de datos**: el contrato de respuesta con la aplicación, la
   validación de las imágenes recibidas, el funcionamiento sin base, y —contra
   PostgreSQL real, en una base dedicada a pruebas— las cuentas, el historial, el
   aislamiento entre usuarios, los reportes, las métricas agregadas, el borrado
   en cascada definido en la propia base, sus restricciones, y la coincidencia
   entre el esquema que producen las migraciones y el que espera el código.

Para comprobar que las pruebas efectivamente detectan regresiones se
desactivaron de forma deliberada, una por vez, dos reglas de seguridad (el
rechazo del porcentaje en sólidos orales y el de la dosis sin marca ni droga).
En ambos casos fallaron cuatro pruebas, incluida la regresión sobre fotografías
reales en el segundo.

La construcción de las pruebas dejó a la vista tres fallas que no se habían
detectado, que se registraron como fallas conocidas (pruebas que se espera que
fallen hasta su corrección) en lugar de corregirse en la misma iteración:

- La palabra "para" del envase de TOFLUX se acepta como principio activo. La
  lista de palabras genéricas excluidas se aplicaba solo a la marca.
- Una cifra como "0.125" se interpreta como ciento veinticinco, porque la regla
  que reconoce el punto de miles ("25.000 UI") admite un cero inicial. El efecto
  se limita al control de rango de plausibilidad.
- Un campo rechazado se registra en la base como verificado contra el registro
  oficial, lo que infla el porcentaje de verificación de las métricas de uso real.

## 26. Evaluación sobre capturas de uso real (oct 2026)

Las 94 fotografías del conjunto de evaluación se tomaron con el propósito de
evaluar: buena iluminación, el envase centrado, sin apuro. La aplicación recibe
otra cosa —lo que la persona logra encuadrar con el teléfono—, y hasta esta
iteración no se había medido el pipeline en esas condiciones.

No se contaba todavía con reportes de usuarios, pero sí con las capturas de las
pruebas de la aplicación realizadas entre el 5 y el 17 de agosto, conservadas por
el registro de diagnóstico. De ellas se tomaron las que no repetían texto ni
correspondían a las 94 fotografías: 53 capturas de once envases, de las cuales
51 pudieron evaluarse (una mostraba dos envases a la vez y otra no tenía
contenido). Solo se dispone del texto entregado por el motor óptico, nunca de la
imagen, y ese texto queda fuera del repositorio por tratarse de un dato de
salud; se conserva únicamente el resultado agregado.

Cada captura se procesó como lo hizo la interfaz —una identificación por toma y
la combinación de las tomas— y se calificó con el mismo criterio de acierto que
las 94 fotografías, ahora concentrado en un único módulo compartido por los
cuadernos y las pruebas automatizadas para que las cifras sean comparables. Seis
de los envases también forman parte de las 94 fotografías y conservan su misma
verdad de referencia.

| Campo | Cobertura | Exactitud | Comunicados incorrectos |
|-------|-----------|-----------|-------------------------|
| Marca | 80 % | 93 % | 3 |
| Principio activo | 84 % | 100 % | 0 |
| Dosis | 82 % | 100 % | 0 |

La lectura de la tabla exige tres salvedades:

- **Ninguna dosis incorrecta.** La garantía central del sistema se mantiene
  también en condiciones reales.
- **Una corrección de la convención de etiquetado.** En las nueve capturas de
  ENANTYUM el sistema comunica "dexketoprofeno trometamina", que es lo que el
  envase imprime, mientras la verdad de referencia registraba "dexketoprofeno".
  La lectura es correcta y la sal forma parte del nombre impreso, de modo que se
  aceptaron ambas formas, en este conjunto y en las 94 fotografías. Sobre estas
  últimas, la exactitud del principio activo pasa de 88,9 % a 90,5 %.
- **Las cifras cuentan capturas, no envases**, y los envases que se leen bien
  tienen muchas tomas. La cobertura superior a la de las 94 fotografías no
  autoriza a concluir que el sistema rinda mejor en uso real.

El conjunto dejó ver una falla que las 94 fotografías no podían mostrar, porque
depende de la escena y no del envase: en dos capturas el texto del teclado que
quedó de fondo ("control option command") se aceptó como marca. Las pérdidas
completas, por su parte, se concentran en envases ausentes del registro
(RELPAX y TEZULINA no se identifican en ninguna de sus tomas), lo que refuerza la
ampliación del registro como la mejora pendiente de mayor rendimiento.

Se evaluó atacar la falla del texto de fondo con el control de coherencia entre
marca y principio activo que ya se aplica al combinar capturas. Sobre los 145
casos de ambos conjuntos ese control marca 19 incoherencias, de las cuales solo
8 son errores reales: las 11 restantes son lecturas correctas que el registro no
puede confirmar, por sus ausencias o por tratarse de compuestos. La relación no
justifica la regla, y la falla queda documentada como limitación; su mitigación
natural está en la captura, guiando a la persona para que el encuadre se limite
al envase.

### Confiabilidad global del sistema

Reunidos los dos conjuntos con verdad de referencia —las 94 fotografías y las 51
capturas de uso real, 145 casos—, el desempeño del sistema tal como queda al
cierre de esta etapa se resume en tres medidas sobre el total de datos (marca,
principio activo y dosis):

| Medida | Valor | Pregunta que responde |
|--------|-------|-----------------------|
| Exactitud | **93,6 %** (277 de 296) | Si el sistema comunica un dato, ¿es correcto? |
| Cobertura | 75,3 % (296 de 393) | De lo que el envase dice, ¿cuánto llega a comunicarse? |
| Efectividad | 70,5 % (277 de 393) | ¿Cuánto se comunica, y correctamente? |

Por campo, la exactitud es del 100 % en la dosis, 94 % en el principio activo y
88 % en la marca; ninguna de las 145 identificaciones comunicó una dosis
incorrecta, resultado que coincide con el de los envases no vistos (sección 21).
El 87 % de los escaneos le comunica a la persona información útil, y cuando el
sistema declara un medicamento reconocido, los tres datos son correctos en el
93 % de los casos.

La distancia entre exactitud y cobertura es la decisión de diseño que atraviesa
todo el desarrollo: ante la duda, el sistema prefiere pedir otra fotografía antes
que arriesgar un dato. La lectura de estas cifras debe tener presente el tamaño de
los conjuntos —una diferencia de pocos casos mueve varios puntos— y que las
capturas de uso real concentran muchas tomas de pocos envases.

---

## 27. Reporte desde el resultado de la identificación (oct 2026)

El reporte de escaneos incorrectos (sección 24) se diseñó sobre el historial: cada
escaneo guardado tiene un identificador y el reporte se dirige a él. La respuesta
de la identificación, sin embargo, no informaba ese identificador, de modo que la
aplicación solo podía ofrecer el reporte desde la pantalla de historial y no
desde la del resultado, que es donde la persona tiene el envase en la mano, o
alguien a su lado que puede advertir el error. Para un público que en muchos
casos no puede contrastar por sí mismo lo que la aplicación comunicó, postergar
el reporte a una visita posterior al historial reduce la cantidad de errores que
llegan a registrarse, y la métrica de reportes ya es de por sí una cota inferior.

La respuesta de la identificación incorpora el identificador del escaneo cuando
este quedó guardado. Es nulo cuando la consulta es anónima, cuando el servicio
corre sin persistencia y cuando el guardado falla, que son exactamente los casos
en que no hay nada que reportar; la aplicación puede así decidir si ofrece el
botón sin hacer otra consulta. El cambio es aditivo y no altera ningún campo
existente. Las pruebas automatizadas verifican que el identificador coincide con
el del historial, que con él se puede reportar, y que es nulo en los tres casos
señalados.


## 28. Dosis de medicamentos combinados (oct 2026)

Una sesión de prueba con la aplicación, con cuarenta escaneos de envases reales,
reveló un error que ninguna medición anterior había registrado. En una caja de
FREVIA, que combina budesonida 160 mcg y formoterol 4,5 mcg, el sistema comunicó
"fumarato formoterol 160 microgramos": la cifra correspondía a la otra droga.
Cada campo había superado su validación por separado —el 160 figura en el
registro como parte de la dosis "160/4,5 mcg"—, pero nada controlaba que la
cifra comunicada correspondiera a la droga nombrada junto a ella.

El mismo error estaba presente, sin haberse advertido, en el conjunto de 94
fotografías: en FABOGESIC PLEN (diclofenac 50 mg y pridinol 4 mg) el sistema
decía "pridinol 50 mg". La medición lo contaba como acierto porque, para los
medicamentos combinados, la verdad de referencia aceptaba cualquiera de las
dosis impresas. Es un ejemplo de cómo un criterio de evaluación razonable puede
ocultar un error que la persona usuaria sí percibiría.

La corrección no intenta decidir a qué droga pertenece cada cifra a partir del
orden en el registro, porque ese orden no es confiable: MENSALGIN FORTE figura
como "ibuprofeno+codeína" con la dosis "30/200 mg", invertida respecto de la
real. En cambio, cuando la marca identificada corresponde a un combinado y la
cifra leída es solo una parte de su dosis registrada, se comunica la dosis
combinada completa ("160 y 4,5 microgramos"). Es lo que imprime el envase,
recuperado del registro y no inventado. No se modifica nada si la cifra es
también una dosis simple registrada de esa marca, y se rechaza cuando aparece en
más de una presentación combinada de la misma marca. Para la verbalización, las
cifras combinadas se unen con "y" en lugar de la barra, que un lector de
pantalla pronunciaría literalmente.

Medida sobre las 94 fotografías, las 51 capturas de uso real y los 40 escaneos
de la sesión de prueba, la regla modificó exactamente los dos casos erróneos y
ningún otro; las cifras de evaluación no cambiaron. La verdad de referencia de
FABOGESIC PLEN pasó a aceptar la dosis combinada, con la convención de que en un
combinado la dosis completa también es correcta.

Queda una limitación: si el medicamento no figura en el registro como combinado,
el error no puede detectarse. Es el caso de NEXT T-FORTE, que sigue comunicando
"paracetamol 50 mg" cuando la cifra corresponde a la vitamina C. Su solución
pasa por la ampliación del registro.


## 29. Palabras excluidas en los dos campos (oct 2026)

El sistema descarta tres grupos de palabras que aparecen en los envases pero no
identifican un medicamento: las sales y modificadores químicos ("sódico",
"clorhidrato", "base"), los nombres de laboratorio y las palabras genéricas
("para", "uso", "vía"). Cada lista se había incorporado para corregir una falla
concreta en un solo campo —las sales para el principio activo, las otras dos para
la marca—, y la palabra seguía pudiendo colarse por el otro. La sesión de prueba
con la aplicación lo mostró en VENTOLIN, donde "base" (de "salbutamol base") se
comunicó como marca; el mismo patrón explicaba una de las fallas conocidas
registradas por las pruebas automatizadas (sección 25), en la que "para" se
comunicaba como principio activo de TOFLUX, y el laboratorio tomado como
principio activo en el conjunto reservado (sección 21).

Las tres listas pasaron a aplicarse a ambos campos. Sobre las 187 lecturas
disponibles el cambio modificó exactamente dos resultados: TOFLUX dejó de
comunicar un principio activo falso, y en VENTOLIN la marca correcta reemplazó a
"base", porque al descartar esa palabra la candidata real quedó primera. Los
errores de principio activo sobre las 94 fotografías bajaron de 6 a 5, y la falla
conocida de TOFLUX dejó de serlo.


## 30. Ruido alrededor de la dosis (oct 2026)

De las 138 dosis que el modelo de etiquetado señaló en las 187 lecturas reales
disponibles, la validación de formato rechazó 20. Algunas eran basura, pero otras
eran dosis correctas acompañadas de ruido del motor óptico: la ele de "ml" leída
como "I" o "i" ("25 mI", "2 g/100 mI"), un trazo pegado a la unidad ("25 mgl") o
palabras que siguen a la dosis ("10 mg 2 0 : <", "2,5 % crema").

La normalización de la dosis incorporó dos pasos, siempre determinísticos y sin
modificar ninguna cifra: la corrección de esas grafías de la unidad cuando están
precedidas por un número, y la aceptación de una dosis completa (número y unidad)
con la que comienza la lectura. Un primer intento, que aceptaba cualquier tramo
inicial con formato válido, dejó pasar una lectura sin sentido en TRIBIOCORT
("1 291 / 7 1 20g"): la validación de formato ignora los espacios y unía esas
cifras sueltas en un número de apariencia legítima. El intento se descartó y se
agregó, en su lugar, una defensa nueva que también protege la lectura tal cual:
se rechaza toda dosis con cifras separadas por espacios, una forma que no aparece
en ninguna dosis real.

Sobre las 187 lecturas el cambio recuperó exactamente tres dosis, las tres
correctas (SINLIP 10 mg, TOFLUX 2 g/100 ml y ESPIRONOLACTONA 25 mg), y no admitió
ninguna incorrecta. En las 94 fotografías la dosis pasó de 45 a 47 aciertos y su
cobertura del 75 % al 78 %, sin dosis incorrectas. Las validaciones posteriores
no cambiaron: "25 ml" en un jarabe se sigue rechazando por ser el contenido del
envase.


## 31. Marcas de uno o dos caracteres (oct 2026)

Para no tomar como marca la basura que el motor óptico extrae de los logotipos
("SS", "IV"), el sistema descarta las palabras de menos de tres caracteres antes
de reconocer la marca, y el clasificador de léxico no contiene clases tan
breves. La consecuencia era que las marcas cuyo núcleo tiene uno o dos caracteres
no se reconocían nunca: en T4 MONTPELLIER el texto se leía sin errores y la marca
se rechazaba en todas las tomas.

Aceptar la palabra breve por sí sola habría sido peligroso. Entre los núcleos de
esa longitud del registro figuran "LA", "IM" (intramuscular), "SL" (sublingual),
"CO" u "ON", que aparecen en cualquier envase sin designar ninguna marca. La regla
adoptada exige, en cambio, que el tramo que el modelo de etiquetado señaló como
marca reproduzca palabra por palabra un nombre comercial completo del registro
("T4 Montpellier 125"). Es una verificación exacta, sin similitud, y la cifra que
acompaña al nombre se trata como dosis y no como parte de la marca.

Sobre las 187 lecturas disponibles la regla se activó únicamente en las cajas de
T4, en todas sus tomas, sin ningún resultado incorrecto. En las 94 fotografías la
marca pasó de 58 a 59 aciertos.


## 32. Producto no reconocido (oct 2026)

Cuando no se identificaba ningún dato, el sistema decía siempre "no pude leer el
envase" y pedía otra fotografía. El análisis de todos esos casos sobre las lecturas
reales mostró dos situaciones distintas. En unas el motor óptico no había leído
nada útil, con una confianza de 56 sobre 100 o menos. En otras el texto se había
leído bien —un sensor de glucosa (SIBIONICS, 95 sobre 100) o un medicamento
ausente del registro (RELPAX, 94 sobre 100)— y lo que fallaba era el
reconocimiento. Para estos últimos el mensaje era falso, y la instrucción de
repetir la foto, inútil.

Cuando no se identifica nada pero el motor leyó con una confianza de al menos 70
y el texto contiene palabras, el sistema comunica ahora: "Pude leer el envase,
pero no reconozco el producto. Puede que no sea un medicamento o que no esté en
el registro que uso". La redacción evita afirmar que el producto no es un
medicamento, porque puede serlo y faltar en el registro. El umbral deja margen
respecto de la lectura defectuosa de mayor confianza observada, y ante la duda se
conserva el mensaje anterior. El estado del resultado no cambia, de modo que la
aplicación no requiere modificaciones: solo varían el mensaje y el rótulo, que
pasa a ser "Producto no reconocido".


## 33. Ruido de escena en el entrenamiento: un experimento sin resultado favorable (oct 2026)

La falla más frecuente de la sesión de prueba con la aplicación fue el texto de
lo que rodeaba a la caja: un teclado de fondo cuyas teclas ("control option
command") terminaron comunicadas como la marca "CONTROL". Una lista de palabras
excluidas habría resuelto ese caso y ningún otro. Se buscó en cambio una solución
general y coherente con el enfoque del proyecto: que el modelo aprendiera a
reconocer el texto ajeno al envase. El generador de datos sintéticos solo
simulaba la caja, de modo que el modelo de etiquetado nunca había visto texto de
la escena.

Se agregó al generador la posibilidad de insertar fragmentos de escena
—palabras comunes, títulos, direcciones, horarios— en una fracción de las
secuencias de entrenamiento, etiquetados como texto ajeno. El vocabulario se
eligió genérico y se excluyeron deliberadamente las palabras de las capturas
reales y las teclas de teclado, para que la medición posterior sobre esas
capturas no resultara favorecida. Los fragmentos se insertan después de armar
cada secuencia, con un generador aleatorio propio, de modo que el resto de los
datos es idéntico; se verificó que, sin ruido, el generador reproduce byte a byte
los datos originales. Se entrenaron dos modelos con los mismos hiperparámetros,
uno con los datos de siempre (control) y otro con un 30 % de secuencias con
ruido de escena.

En datos sintéticos el resultado fue el esperado: ante el mismo conjunto de
prueba con ruido de escena, el modelo de control obtuvo un F1 de 0,897 y el
nuevo, 0,962, sin pérdida apreciable en la prueba original (0,970 frente a
0,968). En datos reales, en cambio, no hubo mejora. Sobre las 94 fotografías el
modelo nuevo perdió una marca y dos principios activos correctos y sumó dos
errores de principio activo; sobre las capturas de uso real comunicó "CONTROL"
en dos casos en que el modelo de control no lo hacía, y la cantidad de falsas
advertencias de envases distintos no varió. La explicación más probable es el
peso que el modelo asigna a que una palabra figure entre las marcas registradas:
el vocabulario genérico casi no compartía palabras con ese registro, de modo que
el modelo aprendió a descartar el ruido sintético pero no el real. Construir
ruido que reproduzca ese caso sin ajustar el modelo a las capturas con que se lo
evalúa no resultó viable en esta etapa.

El modelo no se adoptó. El código del generador se conservó como opción
desactivada por defecto, junto con el cuaderno del experimento, y el texto de la
escena se mantiene como limitación documentada, cuya mitigación natural es la
captura guiada.

El experimento dejó además una observación metodológica: reentrenar con los
mismos datos y los mismos hiperparámetros no reproduce exactamente el modelo en
uso. El modelo de control difiere del de producción en algunos resultados (dos
principios activos más correctos sobre las 94 fotografías, y algunas diferencias
en otros campos), probablemente por cambios de versión en las bibliotecas desde
su entrenamiento original. No se reemplazó el modelo por esa diferencia, porque
elegir entre modelos mirando el mismo conjunto de evaluación sería sobreajustar,
pero queda registrado que el entrenamiento no es enteramente reproducible entre
entornos.


## 34. Corrección de las fallas conocidas restantes (oct 2026)

Las pruebas automatizadas habían dejado registradas tres fallas conocidas (sección
25); la del principio activo de TOFLUX se resolvió en la sección 29. Las otras dos
se corrigieron en esta iteración. La regla que reconoce el punto de miles ("25.000
UI") aceptaba un cero inicial, de modo que una dosis como "0,125 mg" se
interpretaba como ciento veinticinco al evaluar su plausibilidad; ahora exige que
la primera cifra no sea cero. Y un campo rechazado se registraba como verificado
contra el registro oficial —el valor por defecto—, lo que inflaba el porcentaje
de verificación de las métricas de uso real; ahora un campo sin valor nunca figura
como verificado. Ninguna de las dos correcciones modificó el resultado de las 187
lecturas reales disponibles, y el conjunto de pruebas quedó sin fallas conocidas.

---

## Estado actual y próximos pasos

**Backend completo de extremo a extremo**: dataset maestro · CRF entrenado y
validado con 5 experimentos · corrector v3 (clasificador de léxico) · pipeline
de inferencia con umbrales y capas de seguridad para la dosis · OCR con
EasyOCR adoptado tras comparación controlada · evaluación sobre 94 fotos reales
con partición dev/test, sobre 24 envases no vistos y sobre capturas de uso real ·
análisis de error por etapa y calibración de umbrales sobre evidencia · API HTTP
(FastAPI) · base de datos de usuarios (PostgreSQL, esquema versionado) con
minimización de datos sensibles · reportes de error y métricas de uso · pruebas
automatizadas de regresión · empaquetado en Docker.

Los modelos (CRF y clasificador de léxico) se consideran cerrados en esta etapa.
Con las reglas incorporadas a partir del uso de la aplicación (secciones 28 a 32),
la exactitud global sobre los 145 casos con verdad de referencia es del 94,0 %
(280 de 298 datos comunicados; 93,6 % al cierre de la sección 26), con una
cobertura del 75,8 % y sin dosis incorrectas en ninguno de los conjuntos
evaluados.

**Trabajo futuro**:
1. **Ampliar el registro de medicamentos.** El registro disponible (Vademécum
   2018 y listados de PAMI) se compone casi por completo de los medicamentos que
   cubre PAMI, y sus ausencias explican la mayor pérdida del principio activo y la
   totalidad de las identificaciones fallidas de envases como RELPAX o TEZULINA.
   Se identificó una fuente pública que lo resuelve: el buscador de precios de
   medicamentos del Ministerio de Salud, actualizado diariamente, que cubre todo
   lo que se comercializa en farmacias —incluidos los envases ausentes del
   registro actual— con presentaciones en el mismo formato que ya procesa el
   sistema. Incorporarlo requiere reentrenar el clasificador de léxico y volver a
   medir.
2. **Dosis expresadas en unidades ("U").** Algunos productos, como las enzimas
   digestivas, expresan su dosis en unidades de actividad ("4500 U"). El sistema
   no las reconoce: el registro disponible no contiene ninguna dosis en esa
   unidad, de modo que el modelo de etiquetado nunca aprendió a identificarlas.
   Incorporarlas exige ampliar el registro y reentrenar; mientras tanto, la
   dosis no se comunica y se informa que no pudo leerse.
3. **Texto de la escena.** Palabras ajenas al envase que coinciden con marcas
   registradas (sección 26). Enseñárselo al modelo con ruido sintético no dio
   resultado (sección 33); su mitigación natural es la captura guiada.
4. **Ampliar los conjuntos de evaluación**, incluidas fotografías de envases
   tomadas por terceros, y reservar un nuevo conjunto no visto.
5. **Adecuar el simulador de errores de OCR** al motor en uso; un primer intento
   (sección 19) no mejoró los resultados y fue revertido.
6. **Diagnóstico de errores con consentimiento.** Recuperar la capacidad de
   diagnóstico sin volver a guardar el texto del OCR por defecto: una cláusula
   opcional en la aplicación, desmarcada por defecto y revocable, por la que la
   persona acepta compartir el texto leído **solo cuando reporta un error**. La
   aplicación, que ya recibe ese texto en cada identificación, lo enviaría junto
   con el reporte, y el backend lo guardaría en la columna que hoy queda vacía.
   No altera las métricas, que se calculan sobre los datos estructurados; la
   muestra resultante estaría sesgada hacia los errores advertidos, lo que sirve
   para diagnosticar pero no para estimar la tasa de error.
7. **Antes de un despliegue real**: retirar el registro de diagnóstico en disco
   —desde que la base dejó de guardar el texto del OCR, es el único lugar donde
   ese texto se conserva— y fijar la configuración de producción (clave de
   firma, orígenes permitidos).
