# Modelo de datos

La persistencia de ALMA se apoya en **PostgreSQL 16**, único motor tanto en
desarrollo como en producción. El esquema se versiona con **Alembic**: cada
cambio de estructura queda registrado en una migración con sus operaciones de
aplicación y de reversión.

## Qué NO está en la base: el catálogo de medicamentos

El registro oficial de medicamentos (Vademécum Nacional + PAMI, 5.946 filas)
**no es una tabla**: sigue siendo el CSV `data/maestro/medicamentos_master.csv`,
que el pipeline de identificación carga en memoria al arrancar el proceso.

La razón es de arquitectura, no de comodidad. El catálogo se consulta en la
**ruta caliente** de cada identificación: por cada foto, el clasificador de
léxico y la validación de dosis hacen decenas de búsquedas (una por cada palabra
candidata que propone el CRF). Resueltas contra diccionarios en memoria son
lookups de microsegundos; contra la base serían decenas de consultas por foto,
sumando latencia a un camino que ya está afinado y evaluado.

Llevarlo además a PostgreSQL habría creado una segunda copia del mismo dato, con
la obligación permanente de mantener las dos sincronizadas. Se prefirió una única
fuente de verdad. En consecuencia, `escaneo_campos` almacena el texto
identificado (marca, droga, dosis) sin clave foránea a un catálogo relacional.

La base, entonces, guarda **solo datos de usuario**: los genera la aplicación
durante el uso y el usuario puede borrarlos.

## Qué no está, y por qué

**Medicamentos guardados ("mis medicamentos").** Existió una tabla `guardados`
para que el usuario marcara medicamentos de acceso rápido. Se eliminó: no
correspondía a ningún requerimiento relevado ni a ninguna pantalla de los
mockups. Sostener el esquema, los endpoints y la restricción de duplicados de una
función que nadie iba a usar sumaba superficie sin sumar valor.

**Preferencias de accesibilidad.** Los ajustes de voz y de texto (velocidad del
TTS, idioma, tamaño de letra) no se persisten todavía. Se postergaron a una
iteración futura: mientras tanto la aplicación puede sostenerlos en su propio
almacenamiento local, lo que además evita un viaje al servidor para leerlos en
cada arranque. La contrapartida es que no acompañan al usuario si cambia de
dispositivo o reinstala.

Las dos migraciones que quitaron esas tablas conservan su `downgrade()`, de modo
que reponerlas sea directo si se decide hacerlo.

## Las muestras para mejorar el modelo no van en la base

El sesgo conocido del modelo es que entrenamiento y evaluación provienen del
mismo generador sintético, por lo que las métricas son optimistas. Corregirlo
exige lecturas reales de OCR: el par (texto crudo leído, campos que el sistema
devolvió), incluidos los casos en que un campo no se pudo resolver.

Esa recolección **no se hace en la base de datos**, por dos razones:

1. **Privacidad.** El texto crudo del OCR de un envase es dato de salud (Ley
   25.326) y puede incluir el nombre impreso del paciente. Guardarlo en una tabla
   con clave foránea al usuario lo ataría a una cuenta identificada por email y
   apellido. La identidad de quien escaneó, además, no aporta nada al
   entrenamiento: la señal está completa en el par entrada/salida.
2. **Formato.** El destino de esas muestras es un notebook de entrenamiento, no
   una consulta SQL. Un archivo JSONL se carga en una línea con pandas, crece por
   anexado y no obliga a exportar nada.

El mecanismo es `alma_api.debug_log`: escribe cada lectura en
`data/debug/escaneos.jsonl` con el texto crudo, la confianza del OCR y el
resultado completo por campo. Está **desactivado por defecto** y solo se habilita
con `ALMA_DEBUG_LOG=1`; el archivo está fuera del control de versiones. No debe
quedar activo en un despliegue real.

## Diagrama entidad-relación

```mermaid
erDiagram
    USUARIOS ||--o{ ESCANEOS : "realiza"
    ESCANEOS ||--o{ ESCANEO_CAMPOS : "se descompone en"

    USUARIOS {
        int id PK
        string email UK "siempre en minúsculas"
        string password_hash
        string nombre
        string apellido
        timestamptz creado_en
    }
    ESCANEOS {
        int id PK
        int usuario_id FK
        timestamptz fecha
        string nivel "completo | parcial | insuficiente"
        bool confiable
        smallint cantidad_imagenes
    }
    ESCANEO_CAMPOS {
        int id PK
        int escaneo_id FK
        string tipo "marca | droga | dosis"
        string valor
        float confianza
        bool verificado
    }
```

## Decisiones de diseño

### El resultado de un escaneo se guarda por campo

Una identificación no es un dato plano: cada campo tiene su propia confianza y
su propio estado de verificación contra el registro oficial. Modelar
`escaneo_campos` como filas y no como nueve columnas de `escaneos` permite
consultar métricas por campo de forma directa y sumar un campo nuevo sin alterar
la estructura de la tabla principal.

`nivel` y `confiable` son ejes **ortogonales**: `nivel` indica cuánto se pudo
leer y `confiable` con qué certeza. Un escaneo puede ser `completo` y a la vez
no confiable, si la dosis se leyó bien pero no figura en el registro.

### El texto identificado se guarda tal cual

Como no hay catálogo relacional, `escaneo_campos` conserva el texto que el
sistema identificó. Esto además tiene una ventaja propia: sobre el conjunto de
evaluación de 94 envases, 14 marcas y 7 principios activos no figuran en el
registro, y aun así son lecturas correctas que el sistema debe poder comunicar y
almacenar. Guardar el texto no deja ninguno afuera.

La verificación contra el registro oficial sí ocurre, pero **durante la
identificación** y contra el CSV en memoria; su resultado se persiste en el
campo booleano `escaneo_campos.verificado`.

### Restricciones que la base garantiza por sí misma

- **`ON DELETE CASCADE`** en las referencias al usuario y al escaneo. El borrado
  de una cuenta arrastra sus escaneos y los campos de cada uno aunque se ejecute
  con SQL directo, sin depender de que la aplicación lo recuerde. Es el respaldo
  técnico del derecho de supresión (Ley 25.326).
- **Unicidad de `(escaneo_id, tipo)`** en `escaneo_campos`: un escaneo no puede
  tener dos filas del mismo campo.
- **`CHECK`** sobre los conjuntos cerrados (`nivel`, `tipo`), sobre el rango de
  `confianza` (0 a 1) y sobre el email en minúsculas.

### Lo que el esquema deliberadamente no puede almacenar

No existe ninguna columna para la imagen ni para el texto OCR crudo. Al tratarse
de datos de salud (Ley 25.326), la protección es estructural y no una convención
de programación: aunque el código quisiera guardarlos, no hay dónde. La imagen
se procesa en memoria y se descarta.

## Operación

```bash
# Aplicar las migraciones pendientes
alembic upgrade head

# Registrar un cambio de esquema tras editar los modelos
alembic revision --autogenerate -m "descripción del cambio"
```

La URL de conexión se toma de la variable de entorno `DATABASE_URL`, tanto en la
aplicación como en Alembic, de modo que ambas apunten siempre a la misma base y
que ninguna credencial quede versionada.
