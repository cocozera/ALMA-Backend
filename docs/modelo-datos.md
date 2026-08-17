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
fuente de verdad. En consecuencia, `escaneos` y `guardados` almacenan el texto
identificado (marca, droga, dosis) sin clave foránea a un catálogo relacional.

La base, entonces, guarda **solo datos de usuario**: los genera la aplicación
durante el uso y el usuario puede borrarlos.

## Qué queda para más adelante: las preferencias de accesibilidad

Los ajustes de voz y de texto (velocidad del TTS, idioma, tamaño de letra) **no
se persisten todavía**. Se postergaron a una iteración futura: mientras tanto la
aplicación puede sostenerlos en su propio almacenamiento local, que además evita
un viaje al servidor para leerlos en cada arranque. La contrapartida es que no
acompañan al usuario si cambia de dispositivo o reinstala.

La migración que las quitó conserva su `downgrade()`, de modo que reponerlas
sea directo cuando se decida hacerlo.

## Diagrama entidad-relación

```mermaid
erDiagram
    USUARIOS ||--o{ ESCANEOS : "realiza"
    USUARIOS ||--o{ GUARDADOS : "guarda"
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
    GUARDADOS {
        int id PK
        int usuario_id FK
        string marca
        string droga
        string dosis
        timestamptz creado_en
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

Como no hay catálogo relacional, `escaneos` (vía `escaneo_campos`) y `guardados`
conservan el texto que el sistema identificó. Esto además tiene una ventaja
propia: sobre el conjunto de evaluación de 94 envases, 14 marcas y 7 principios
activos no figuran en el registro, y aun así son lecturas correctas que el
sistema debe poder comunicar y almacenar. Guardar el texto no deja ninguno afuera.

La verificación contra el registro oficial sí ocurre, pero **durante la
identificación** y contra el CSV en memoria; su resultado se persiste en el
campo booleano `escaneo_campos.verificado`.

### Restricciones que la base garantiza por sí misma

- **`ON DELETE CASCADE`** en todas las referencias al usuario. El borrado de una
  cuenta arrastra escaneos, campos y guardados aunque se ejecute con SQL
  directo, sin depender de que la aplicación lo recuerde. Es el respaldo
  técnico del derecho de supresión (Ley 25.326).
- **Unicidad de guardados** por `(usuario_id, marca, droga, dosis)`, declarada
  `NULLS NOT DISTINCT`: sin esa cláusula, dos guardados sin dosis no chocarían
  entre sí y el mismo medicamento se podría guardar tantas veces como se toque
  el botón.
- **`CHECK`** sobre los conjuntos cerrados (`nivel`, `tipo`), sobre el rango de
  `confianza` y sobre el email en minúsculas.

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
