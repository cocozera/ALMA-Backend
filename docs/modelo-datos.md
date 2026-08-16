# Modelo de datos

La persistencia de ALMA se apoya en **PostgreSQL 16**, único motor tanto en
desarrollo como en producción. El esquema se versiona con **Alembic**: cada
cambio de estructura queda registrado en una migración con sus operaciones de
aplicación y de reversión.

## Dos mitades con reglas distintas

El esquema separa dos clases de información que se comportan de manera opuesta:

| | Catálogo | Datos de usuario |
|---|---|---|
| Tablas | `medicamentos` | `usuarios`, `preferencias`, `escaneos`, `escaneo_campos`, `guardados` |
| Origen | Vademécum Nacional y PAMI | La aplicación |
| Escritura | Carga por lote, incremental | Durante el uso |
| Borrado | Nunca | A pedido del usuario |

El catálogo es una tabla de referencia de solo lectura para la aplicación: se
puebla con `alma_db.cargar_maestro` y crece a medida que se incorporan los
registros de cada período. Los datos de usuario se crean y se borran con la
cuenta.

## Diagrama entidad-relación

```mermaid
erDiagram
    USUARIOS ||--|| PREFERENCIAS : "configura"
    USUARIOS ||--o{ ESCANEOS : "realiza"
    USUARIOS ||--o{ GUARDADOS : "guarda"
    ESCANEOS ||--o{ ESCANEO_CAMPOS : "se descompone en"
    MEDICAMENTOS |o--o{ ESCANEOS : "identifica"
    MEDICAMENTOS |o--o{ GUARDADOS : "referencia"

    USUARIOS {
        int id PK
        string email UK "siempre en minúsculas"
        string password_hash
        string nombre
        string apellido
        timestamptz creado_en
    }
    PREFERENCIAS {
        int usuario_id PK,FK
        float velocidad_voz
        string idioma
        string tamano_texto
    }
    MEDICAMENTOS {
        int id PK
        string nombre_comercial "UK con principio_activo y dosis"
        string principio_activo
        string dosis "nulo si el registro no la informa"
        string forma
        string presentacion
        string laboratorio
        string fuentes
        timestamptz actualizado_en
    }
    ESCANEOS {
        int id PK
        int usuario_id FK
        int medicamento_id FK "nulo si no se pudo vincular"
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
        int medicamento_id FK
        string marca
        string droga
        string dosis
        string alias
        string notas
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

### El vínculo con el catálogo es opcional

`escaneos.medicamento_id` y `guardados.medicamento_id` admiten nulo. No es una
concesión: sobre el conjunto de evaluación de 94 envases, 14 marcas y 7
principios activos no figuran en el registro. Exigir la referencia dejaría fuera
justamente los casos que el sistema debe poder comunicar. El valor de texto se
guarda siempre, con vínculo o sin él.

La resolución del vínculo usa **igualdad exacta**, nunca similitud aproximada,
en línea con el criterio que rige el resto del sistema. Como el registro guarda
la marca con su presentación incorporada (`IBUPIRAC 600 MG`) y el modelo devuelve
el núcleo (`IBUPIRAC`), la comparación se hace también contra la primera palabra
del nombre comercial, y la droga y la dosis actúan de desempate. Ante más de una
fila compatible no se vincula nada.

### Restricciones que la base garantiza por sí misma

- **`ON DELETE CASCADE`** en todas las referencias al usuario. El borrado de una
  cuenta arrastra preferencias, escaneos, campos y guardados aunque se ejecute
  con SQL directo, sin depender de que la aplicación lo recuerde. Es el
  respaldo técnico del derecho de supresión (Ley 25.326).
- **Clave natural del catálogo** sobre `(nombre_comercial, principio_activo,
  dosis)`, declarada `NULLS NOT DISTINCT`. Sin esa cláusula, las 1.741 filas sin
  dosis registrada escaparían al control de unicidad. Es lo que permite que la
  carga periódica sea idempotente.
- **Unicidad de guardados** por `(usuario_id, marca, droga, dosis)`: el mismo
  medicamento no se puede guardar dos veces.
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

# Cargar o actualizar el catálogo (idempotente)
python -m alma_db.cargar_maestro

# Registrar un cambio de esquema tras editar los modelos
alembic revision --autogenerate -m "descripción del cambio"
```

La URL de conexión se toma de la variable de entorno `DATABASE_URL`, tanto en la
aplicación como en Alembic, de modo que ambas apunten siempre a la misma base y
que ninguna credencial quede versionada.
