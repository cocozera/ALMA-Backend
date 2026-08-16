# Arquitectura de ALMA

## Arquitectura general (cliente–servidor)

La aplicación se divide en dos componentes que se comunican por HTTP: la
aplicación móvil (captura y voz) y el backend (procesamiento e identificación).
El modelo de clasificación se ejecuta en el servidor; el teléfono solo captura la
imagen y reproduce el resultado por voz.

```mermaid
flowchart TB
    subgraph Movil["📱 Aplicación móvil (Flutter / Android)"]
        cam["Cámara<br/>captura del envase"]
        tts["Síntesis de voz<br/>(TTS on-device)"]
    end

    subgraph Servidor["🖥️ Backend (contenedor Docker)"]
        api["API FastAPI<br/>/identificar · /auth · /usuario · /medicamentos"]
        subgraph Pipeline["Pipeline de identificación"]
            prep["Preprocesamiento<br/>OpenCV"]
            ocr["OCR<br/>EasyOCR (español)"]
            crf["CRF<br/>etiqueta MARCA / DROGA / DOSIS / ruido"]
            clf["Clasificador de léxico<br/>corrige palabras dañadas"]
            val["Reglas de validación<br/>+ umbrales de confianza"]
        end
        csv[("CSV maestro<br/>ANMAT + PAMI<br/>5.946 medicamentos<br/>(leído en memoria)")]
        carga["alma_db.cargar_maestro<br/>(carga incremental, idempotente)"]
        subgraph Postgres["PostgreSQL"]
            catalogo[("medicamentos<br/>catálogo oficial<br/>(solo lectura para la app)")]
            userdb[("usuarios · preferencias<br/>escaneos · escaneo_campos<br/>guardados<br/>(sin imágenes ni OCR)")]
        end
    end

    cam -->|"foto (HTTP)"| api
    api --> prep --> ocr --> crf --> clf --> val
    csv -.->|"léxico + validación de dosis"| clf
    csv -.-> val
    csv -->|"carga por lote,<br/>mes a mes"| carga --> catalogo
    val -->|"JSON: marca, droga, dosis,<br/>confianzas y alertas"| api
    api <-->|"resultado estructurado<br/>si hay sesión"| userdb
    userdb -.->|"medicamento_id<br/>(vínculo opcional)"| catalogo
    api -->|"respuesta (HTTP)"| tts
```

El pipeline de identificación **sigue leyendo el CSV maestro en memoria**, sin
cambios: es la ruta caliente (cada foto) y no conviene acoplarla a la base. El
catálogo en PostgreSQL es una copia con integridad referencial, poblada por
lote desde el mismo CSV, que permite vincular cada escaneo o guardado a una
fila concreta del registro oficial (`medicamento_id`).

Nota de privacidad: la base de datos de usuario **no almacena las imágenes ni el
texto crudo del OCR** (datos de salud sensibles, Ley 25.326). Solo persiste el
resultado estructurado mínimo. La imagen se procesa en memoria y se descarta.

## Flujo de datos y decisión

Cada campo (marca, droga, dosis) se acepta solo si supera el umbral de confianza;
si no, se emite una alerta de relectura. La dosis, además, se valida contra el
registro oficial. El sistema prioriza rechazar antes que comunicar un dato
incorrecto.

```mermaid
flowchart TB
    foto["Foto del envase"] --> prep["Preprocesamiento OpenCV<br/>recorte de caja · grises · denoise · deskew"]
    prep --> ocr["EasyOCR → texto crudo<br/>+ confianza de lectura"]
    ocr --> crf["CRF: etiquetado BIO por token"]
    crf --> ent{"¿Entidad<br/>encontrada?"}
    ent -->|no| alerta["Alerta:<br/>'volvé a intentar'"]
    ent -->|"marca / droga"| clf["Clasificador de léxico<br/>reconoce la palabra real"]
    ent -->|dosis| dose["Normalización determinística<br/>(sin modelo generativo)"]

    clf --> conf{"¿confianza ≥ umbral<br/>y palabra en el léxico?"}
    conf -->|no| alerta
    conf -->|sí| ok_md["Campo aceptado"]

    dose --> dval{"¿formato válido<br/>y dosis registrada<br/>para el medicamento?"}
    dval -->|no| alerta
    dval -->|sí| ok_d["Dosis aceptada"]

    ok_md --> resp["Respuesta JSON"]
    ok_d --> resp
    alerta --> resp
```

## Roles del dataset maestro

El dataset maestro (unificación de Vademécum Nacional + PAMI) cumple **cuatro
funciones** en la arquitectura, lo que refuerza la trazabilidad con el registro
oficial de medicamentos:

1. **Entrenamiento**: fuente de los datos sintéticos con los que se entrenan el
   CRF y el clasificador de léxico.
2. **Léxico**: define el vocabulario cerrado de marcas y principios activos que
   el clasificador puede emitir (no puede inventar un medicamento inexistente).
3. **Validación**: la dosis leída debe existir en el registro para el medicamento
   identificado; en caso contrario, se rechaza.
4. **Catálogo relacional**: se carga también en PostgreSQL (`alma_db.cargar_maestro`),
   como tabla `medicamentos` de solo lectura. Es lo que permite vincular cada
   escaneo o guardado a una fila concreta del registro, con integridad
   referencial, y consultarlo desde `GET /medicamentos`.

Los tres primeros roles usan el CSV en memoria (ruta caliente, sin acoplar el
pipeline a la base); el cuarto es exclusivo de la capa de persistencia.

## Modelo de datos (PostgreSQL)

El esquema completo, con su diagrama entidad-relación y la justificación de cada
decisión, está en **[modelo-datos.md](modelo-datos.md)**. En resumen:

- Seis tablas: `medicamentos` (catálogo oficial), `usuarios`, `preferencias`,
  `escaneos`, `escaneo_campos` y `guardados`.
- El **catálogo de medicamentos** vive en la misma base, como tabla de
  referencia de solo lectura para la aplicación, y se carga de forma incremental
  con `alma_db.cargar_maestro`. El pipeline de identificación sigue leyendo el
  maestro en memoria: la tabla aporta integridad referencial y consultas, no
  reemplaza esa carga.
- El resultado de cada identificación se descompone en una fila por campo
  (`escaneo_campos`), conservando la confianza y la verificación contra el
  registro oficial de cada uno.
- El esquema se versiona con **Alembic**; las migraciones se aplican al arrancar
  el contenedor.

Nótese la ausencia deliberada de columnas para imágenes o texto OCR: la
minimización de datos sensibles es estructural.

## Componentes del backend (código)

| Módulo | Responsabilidad |
|---|---|
| `src/alma_api/` | API HTTP (FastAPI): endpoints de identificación, autenticación y usuario. |
| `src/alma_db/` | Base de datos (SQLAlchemy): modelos, auth (JWT/bcrypt), esquemas, carga del catálogo y persistencia de escaneos. |
| `alembic/` | Migraciones versionadas del esquema. |
| `src/alma_ocr/` | Preprocesamiento de imagen (OpenCV) y OCR (EasyOCR en producción; Tesseract disponible para comparación). |
| `src/alma_model/pipeline.py` | Orquesta CRF + clasificador + validación + decisión. |
| `src/alma_model/features.py` | Features del CRF (léxicas, de dominio, contexto). |
| `src/alma_model/clasificador.py` | Clasificador de léxico (corrección post-OCR). |
| `src/alma_data/` | Construcción del dataset maestro. |

Todo el backend corre como **un único proceso** dentro de un contenedor Docker;
los modelos (CRF ~2 MB, clasificador ~10 MB) se cargan una sola vez al iniciar.
