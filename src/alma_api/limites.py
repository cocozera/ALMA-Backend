# Límite de intentos en memoria (la API corre en un solo proceso) contra fuerza bruta y saturación.

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

MENSAJE = "Demasiados intentos seguidos. Esperá un momento y volvé a probar."
MENSAJE_OCUPADO = "El servicio está ocupado con otros escaneos. Probá de nuevo en unos segundos."


class Limite:
    def __init__(self, cantidad: int, segundos: float) -> None:
        self.cantidad = cantidad
        self.segundos = segundos
        self._golpes: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def espera(self, clave: str) -> float:
        # Registra el intento y devuelve 0 si se permite, o los segundos que faltan.
        ahora = time.monotonic()
        with self._lock:
            golpes = self._golpes[clave]
            while golpes and golpes[0] <= ahora - self.segundos:
                golpes.popleft()
            if len(golpes) >= self.cantidad:
                return self.segundos - (ahora - golpes[0])
            golpes.append(ahora)
            if len(self._golpes) > 10_000:
                for k in [k for k, v in self._golpes.items() if not v]:
                    del self._golpes[k]
            return 0.0

    def verificar(self, clave: str) -> None:
        espera = self.espera(clave)
        if espera:
            raise HTTPException(
                status_code=429, detail=MENSAJE,
                headers={"Retry-After": str(max(1, math.ceil(espera)))},
            )

    def reiniciar(self) -> None:
        with self._lock:
            self._golpes.clear()


LOGIN_IP = Limite(5, 60)
LOGIN_EMAIL = Limite(5, 60)
REGISTRO_IP = Limite(10, 3600)
ESCANEO = Limite(4, 60)
OLVIDE_IP = Limite(5, 3600)
OLVIDE_EMAIL = Limite(3, 3600)
REENVIO = Limite(3, 3600)
CAMBIO_CONTRASENA_IP = Limite(10, 3600)
TODOS = (LOGIN_IP, LOGIN_EMAIL, REGISTRO_IP, ESCANEO, OLVIDE_IP, OLVIDE_EMAIL, REENVIO,
         CAMBIO_CONTRASENA_IP)

MAX_EN_COLA = 4  # uno procesándose y hasta 3 esperando


class Cola:
    def __init__(self, maximo: int) -> None:
        self.maximo = maximo
        self.esperando = 0
        self._lock = threading.Lock()

    def entrar(self) -> None:
        with self._lock:
            if self.esperando >= self.maximo:
                raise HTTPException(
                    status_code=503, detail=MENSAJE_OCUPADO, headers={"Retry-After": "15"},
                )
            self.esperando += 1

    def salir(self) -> None:
        with self._lock:
            self.esperando -= 1


COLA_OCR = Cola(MAX_EN_COLA)


def ip(request: Request) -> str:
    return request.client.host if request.client else "desconocida"


def reiniciar() -> None:
    for limite in TODOS:
        limite.reiniciar()
