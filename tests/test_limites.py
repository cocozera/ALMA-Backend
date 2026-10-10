from __future__ import annotations

import threading
import time

import pytest

from alma_api import limites

IBUPIRAC = "IBUPIRAC Ibuprofeno 600 mg 10 Cápsulas Blandas"


def test_ventana_deslizante(monkeypatch):
    reloj = [1000.0]
    monkeypatch.setattr(limites.time, "monotonic", lambda: reloj[0])
    lim = limites.Limite(2, 60)
    assert lim.espera("a") == 0 and lim.espera("a") == 0
    assert lim.espera("a") == pytest.approx(60)
    assert lim.espera("b") == 0
    reloj[0] += 61
    assert lim.espera("a") == 0


@pytest.mark.db
def test_login_frena_al_sexto_intento(cliente_db, registrar):
    registrar()
    malo = {"email": "ana@example.com", "password": "equivocada"}
    codigos = [cliente_db.post("/auth/login", json=malo).status_code for _ in range(6)]
    assert codigos == [401] * 5 + [429]
    r = cliente_db.post("/auth/login", json=malo)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert "Esperá un momento" in r.json()["detail"]


@pytest.mark.db
def test_login_cuenta_por_email_aunque_cambie_la_ip(cliente_db, registrar, monkeypatch):
    registrar()
    ips = iter(f"10.0.0.{i}" for i in range(20))
    monkeypatch.setattr(limites, "ip", lambda request: next(ips))
    malo = {"email": "ana@example.com", "password": "equivocada"}
    codigos = [cliente_db.post("/auth/login", json=malo).status_code for _ in range(6)]
    assert codigos[-1] == 429


def test_escaneos_por_minuto(cliente, ocr_falso, png):
    ocr_falso.extend([IBUPIRAC] * 5)
    codigos = [cliente.post("/identificar", files={"imagen": ("a.png", png, "image/png")}).status_code
               for _ in range(5)]
    assert codigos == [200] * 4 + [429]


def test_cola_llena_responde_ocupado(cliente, monkeypatch, png):
    from alma_api import main
    from alma_model.pipeline import identificar

    monkeypatch.setattr(limites, "ESCANEO", limites.Limite(100, 60))
    monkeypatch.setattr(limites, "COLA_OCR", limites.Cola(2))
    liberar = threading.Event()

    def _lento(arr, umbral, preprocesar):
        liberar.wait(5)
        return identificar("", umbral), "", 90.0

    monkeypatch.setattr(main, "identificar_desde_array", _lento)
    enviar = lambda: cliente.post("/identificar", files={"imagen": ("a.png", png, "image/png")})
    hilos = [threading.Thread(target=enviar) for _ in range(2)]
    for h in hilos:
        h.start()
    while limites.COLA_OCR.esperando < 2:
        time.sleep(0.01)
    r = enviar()
    liberar.set()
    for h in hilos:
        h.join()
    assert r.status_code == 503 and "ocupado" in r.json()["detail"]
    assert limites.COLA_OCR.esperando == 0
