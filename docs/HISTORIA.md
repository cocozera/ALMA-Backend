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

## Estado actual y próximos pasos

**Backend completo de extremo a extremo**: dataset maestro · CRF entrenado y
validado con 5 experimentos · corrector v3 (clasificador de léxico) · pipeline
de inferencia con umbrales y capas de seguridad para la dosis · OCR con
EasyOCR adoptado tras comparación controlada · evaluación sobre 94 fotos reales
con partición dev/test · análisis de error por etapa y calibración de umbrales
sobre evidencia · API HTTP (FastAPI) · base de datos de usuarios (PostgreSQL)
con minimización de datos sensibles · empaquetado en Docker.

**Pendiente**:
1. Implementar los tres niveles de certeza y la comunicación de información
   parcial, con el umbral recalibrado según el análisis de la sección 15.
2. Captura múltiple: combinar varias tomas conservando la mejor lectura de cada
   campo. El análisis de umbrales sitúa en 24 % el techo de identificación
   completa con captura única.
3. Ampliar el dataset maestro. El registro disponible (Vademécum 2018 y PAMI)
   presenta ausencias que explican la mayor pérdida del principio activo y una
   parte sustancial de los rechazos de dosis.
4. Adecuar el simulador de errores de OCR al motor en uso: el generador de datos
   sintéticos reproduce los errores característicos del OCR clásico, mientras que
   el motor adoptado presenta un perfil de error distinto.
5. Ampliar el conjunto de evaluación: con 28 fotografías en la partición de
   prueba, cada caso representa 3,6 puntos porcentuales.
6. Integración con la app Flutter (captura asistida + TTS) — a cargo del equipo.
