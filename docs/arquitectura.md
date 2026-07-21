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
        api["API FastAPI<br/>POST /identificar"]
        subgraph Pipeline["Pipeline de identificación"]
            prep["Preprocesamiento<br/>OpenCV"]
            ocr["OCR<br/>Tesseract (español)"]
            crf["CRF<br/>etiqueta MARCA / DROGA / DOSIS / ruido"]
            clf["Clasificador de léxico<br/>corrige palabras dañadas"]
            val["Reglas de validación<br/>+ umbrales de confianza"]
        end
        datos[("Dataset maestro<br/>ANMAT + PAMI<br/>5.946 medicamentos")]
    end

    cam -->|"foto (HTTP)"| api
    api --> prep --> ocr --> crf --> clf --> val
    datos -.->|"léxico + validación de dosis"| clf
    datos -.-> val
    val -->|"JSON: marca, droga, dosis,<br/>confianzas y alertas"| api
    api -->|"respuesta (HTTP)"| tts
```

## Flujo de datos y decisión

Cada campo (marca, droga, dosis) se acepta solo si supera el umbral de confianza;
si no, se emite una alerta de relectura. La dosis, además, se valida contra el
registro oficial. El sistema prioriza rechazar antes que comunicar un dato
incorrecto.

```mermaid
flowchart TB
    foto["Foto del envase"] --> prep["Preprocesamiento OpenCV<br/>recorte de caja · grises · denoise · deskew"]
    prep --> ocr["Tesseract → texto crudo<br/>+ confianza de lectura"]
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

El dataset maestro (unificación de Vademécum Nacional + PAMI) cumple **tres
funciones** en la arquitectura, lo que refuerza la trazabilidad con el registro
oficial de medicamentos:

1. **Entrenamiento**: fuente de los datos sintéticos con los que se entrenan el
   CRF y el clasificador de léxico.
2. **Léxico**: define el vocabulario cerrado de marcas y principios activos que
   el clasificador puede emitir (no puede inventar un medicamento inexistente).
3. **Validación**: la dosis leída debe existir en el registro para el medicamento
   identificado; en caso contrario, se rechaza.

## Componentes del backend (código)

| Módulo | Responsabilidad |
|---|---|
| `src/alma_api/` | API HTTP (FastAPI): recibe la foto, devuelve la identificación. |
| `src/alma_ocr/` | Preprocesamiento de imagen (OpenCV) y OCR (Tesseract). |
| `src/alma_model/pipeline.py` | Orquesta CRF + clasificador + validación + decisión. |
| `src/alma_model/features.py` | Features del CRF (léxicas, de dominio, contexto). |
| `src/alma_model/clasificador.py` | Clasificador de léxico (corrección post-OCR). |
| `src/alma_data/` | Construcción del dataset maestro. |

Todo el backend corre como **un único proceso** dentro de un contenedor Docker;
los modelos (CRF ~2 MB, clasificador ~10 MB) se cargan una sola vez al iniciar.
