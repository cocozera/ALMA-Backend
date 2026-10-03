# Garantías de seguridad sanitaria de la dosis.
#
# Cada caso de este archivo sale de una falla real o de una regla que la
# historia del desarrollo justifica (docs/HISTORIA.md). Si alguno se rompe, el
# sistema volvió a poder comunicar una dosis incorrecta, o dejó de comunicar
# una correcta que ya comunicaba.
#
# Hay dos niveles: las reglas probadas aisladas, con la marca y la droga dadas
# (no dependen de lo que prediga el CRF), y el pipeline completo sobre texto OCR.

from __future__ import annotations

import pytest

from alma_model.pipeline import (
    Campo, Identificacion, _validar_dosis_semantica, identificar,
)

pytestmark = pytest.mark.usefixtures("modelos")


def _ident(marca: str | None, droga: str | None) -> Identificacion:
    return Identificacion(
        marca=Campo(marca, 0.9, marca or "") if marca else None,
        droga=Campo(droga, 0.9, droga or "") if droga else None,
    )


class TestReglasAisladas:
    # _validar_dosis_semantica: (estado, mensaje) con estado en
    # verificada / sin_verificar / rechazada.

    def test_dosis_registrada_se_verifica(self):
        estado, _ = _validar_dosis_semantica(
            _ident("IBUPIRAC", "ibuprofeno"), "600 mg", "IBUPIRAC 600 mg comprimidos"
        )
        assert estado == "verificada"

    def test_dosis_huerfana_se_rechaza(self):
        # Coherencia (veto): sin marca ni droga, una dosis no se comunica.
        estado, _ = _validar_dosis_semantica(_ident(None, None), "500 mg", "500 mg")
        assert estado == "rechazada"

    def test_porcentaje_en_capsulas_se_rechaza(self):
        # El "3%" de la sección 7: sintácticamente válido, farmacéuticamente imposible.
        estado, motivo = _validar_dosis_semantica(
            _ident("IBUPIRAC", "ibuprofeno"), "3%", "IBUPIRAC 10 Cápsulas Blandas"
        )
        assert estado == "rechazada"
        assert "porcentaje" in motivo

    def test_porcentaje_en_suspension_pasa(self):
        # Mismo medicamento, otra forma: IBUPIRAC suspensión 4% existe.
        estado, _ = _validar_dosis_semantica(
            _ident("IBUPIRAC", "ibuprofeno"), "4%", "IBUPIRAC suspensión oral"
        )
        assert estado != "rechazada"

    def test_forma_ambigua_no_concluye(self):
        # Si el texto menciona sólido y líquido a la vez, la regla de forma no
        # decide nada (no puede rechazar por eso).
        estado, _ = _validar_dosis_semantica(
            _ident("IBUPIRAC", "ibuprofeno"), "4%", "comprimidos suspensión"
        )
        assert estado != "rechazada"

    @pytest.mark.parametrize("dosis", ["60000 mg", "0.0001 mg", "200%"])
    def test_fuera_de_rango_absoluto_se_rechaza(self, dosis):
        estado, _ = _validar_dosis_semantica(
            _ident("IBUPIRAC", "ibuprofeno"), dosis, "IBUPIRAC"
        )
        assert estado == "rechazada"

    def test_unidad_de_otra_familia_se_rechaza(self):
        # El paracetamol se dosifica en masa: unas UI son imposibles.
        estado, _ = _validar_dosis_semantica(
            _ident("TAFIROL", "paracetamol"), "500 UI", "TAFIROL"
        )
        assert estado == "rechazada"

    def test_misma_familia_otra_escala_pasa(self):
        # Falla real SL B12: la B12 figura en mcg y el envase dice "1 mg".
        estado, _ = _validar_dosis_semantica(
            _ident(None, "cianocobalamina"), "1 mg", "Cianocobalamina Comprimidos"
        )
        assert estado != "rechazada"

    @pytest.mark.parametrize("marca, droga, dosis, texto", [
        ("ANTIHEMORROIDAL FARMA", "LIDOCAINA", "20 g", "Crema Rectal 20 g"),
        ("PALDAR", "hidrocortisona", "15 g", "Uso externo 15 g Crema dérmica"),
    ])
    def test_contenido_del_envase_no_es_dosis(self, marca, droga, dosis, texto):
        # Las dos fallas reales, con la marca y la droga que leyó el pipeline.
        estado, motivo = _validar_dosis_semantica(_ident(marca, droga), dosis, texto)
        assert estado == "rechazada"
        assert "contenido" in motivo

    def test_concentracion_con_denominador_pasa(self):
        # Toflux "2 g/100 ml" es una concentración, no el contenido.
        estado, _ = _validar_dosis_semantica(
            _ident("TOFLUX", "acetilcisteina"), "2 g/100 ml", "Polvo para solución oral"
        )
        assert estado != "rechazada"

    def test_gramos_en_comprimidos_pasa(self):
        # La regla del contenido es solo para formas no sólidas.
        estado, _ = _validar_dosis_semantica(
            _ident("TAFIROL", "paracetamol"), "1 g", "TAFIROL 1 g comprimidos"
        )
        assert estado != "rechazada"

    def test_presentacion_ausente_del_registro_queda_sin_verificar(self):
        # Registro como señal, no como veto: Tafirol Forte 650 mg es real pero
        # no figura en el maestro. Se informa con salvedad, no se descarta.
        estado, mensaje = _validar_dosis_semantica(
            _ident("TAFIROL", "paracetamol"), "650 mg", "TAFIROL FORTE comprimidos"
        )
        assert estado == "sin_verificar"
        assert "registro" in mensaje


class TestPipelineCompleto:
    def test_foto_real_ibupirac(self, ocr_cache):
        r = identificar(ocr_cache["ibupirac600mg.jpeg"])
        assert (r.marca.valor, r.droga.valor, r.dosis.valor) == (
            "IBUPIRAC", "ibuprofeno", "600 mg"
        )
        assert r.dosis.verificado and r.confiable

    def test_foto_real_ibupirac_con_3_por_ciento(self, ocr_cache):
        # El texto real de la foto, con la dosis cambiada por la que el OCR leyó
        # del diseño de la caja. Tiene que rechazarse y pedir otra foto.
        texto = ocr_cache["ibupirac600mg.jpeg"].replace("600 mg", "3%")
        r = identificar(texto)
        assert r.dosis is not None and r.dosis.valor is None
        assert any("porcentaje" in a for a in r.alertas)
        assert "3" not in r.mensaje.split("IBUPIRAC")[-1]

    def test_dosis_sin_marca_ni_droga_no_se_comunica(self):
        r = identificar("Lote A123 500 mg Vto 08/2027")
        assert r.dosis is None or r.dosis.valor is None
        assert r.estado == "ilegible"

    @pytest.mark.parametrize("archivo", [
        "Antihemorrodial_Denver_Farma.jpeg", "Paldar H.jpeg",
    ])
    def test_fotos_reales_contenido_del_pomo(self, ocr_cache, archivo):
        r = identificar(ocr_cache[archivo])
        assert r.dosis is not None and r.dosis.valor is None

    def test_fuera_de_rango(self):
        r = identificar("IBUPIRAC Ibuprofeno 60000 mg comprimidos")
        assert r.dosis.valor is None

    def test_unidad_corregida_sintrom(self):
        r = identificar("SINTROM Acenocumarol Amg 20 comprimidos")
        assert r.dosis.valor == "4mg"

    def test_simbolo_registrado_pegado_a_la_marca(self):
        # "Enantyum?" (así lee el OCR el ®) hundía la confianza del CRF.
        r = identificar(
            "Enantyum? 25 mg Dexketoprofeno trometamol 20 comprimidos recubiertos"
        )
        assert r.marca.valor == "ENANTYUM"

    def test_dosis_impresa_sin_unidad_junto_a_la_marca(self):
        # "Losacor 50": la unidad se recupera del registro, no se inventa.
        r = identificar("LOSACOR 50 Losartan potasico 30 comprimidos recubiertos")
        assert r.dosis.valor == "50 mg"

    def test_numero_lejos_de_la_marca_no_se_toma_como_dosis(self):
        # El "30" de "30 comprimidos" no está pegado a la marca.
        r = identificar("LOSACOR Losartan potasico Venta bajo receta 30 comprimidos")
        assert r.dosis is None or r.dosis.valor != "30 mg"

    def test_texto_vacio(self):
        r = identificar("")
        assert r.estado == "ilegible" and not r.comunicable

    def test_basura_no_inventa_nada(self):
        r = identificar("xq zzk ## 12 ab")
        assert not r.comunicable

    # Antes era una falla conocida (xfail): "para" se excluía solo para la marca.
    def test_palabra_generica_no_es_droga(self, ocr_cache):
        r = identificar(ocr_cache["Toflux.jpeg"])
        assert r.droga is None or r.droga.valor is None or "para" not in r.droga.valor.lower()

    def test_sal_quimica_no_es_marca(self):
        # Lectura real de VENTOLIN (uso de la app, oct 2026): "base" de "Salbutamol
        # base" salía como MARCA porque las sales se excluían solo para la droga.
        texto = (
            "Ventolin Salbutamol 5 mglml 20 ml Solución para nebulizar Industria "
            "Argentina Cada 100 mi contiene Salbutamol base (como Sutato de "
            "Solbutamo 0,509"
        )
        r = identificar(texto)
        assert r.marca is None or r.marca.valor is None or "BASE" not in r.marca.valor.upper()


class TestDosisCombinadas:
    # Una cifra que es parte de una dosis combinada no se atribuye a una sola
    # droga: se comunica la dosis combinada completa del registro.

    # Lectura real de una caja de FREVIA en el uso de la app (budesonida 160 mcg
    # + formoterol 4,5 mcg). Antes de la regla se decía "formoterol 160 mcg".
    FREVIA = (
        "120 Inholoolonoa Frevia Budesonida 160 mcg Fumarato de formoterol "
        "dihidratado 4,5 mcg 160/4,5 micaogromos / Suspensión presurizada para "
        "inhalacion oral Venta Bajo Receta"
    )

    def test_frevia_dice_la_dosis_combinada(self):
        r = identificar(self.FREVIA)
        assert r.dosis.valor == "160/4.5 mcg"
        assert r.dosis.verificado
        assert "160 y 4.5 microgramos" in r.mensaje
        assert "160 microgramos" not in r.mensaje

    def test_fabogesic_foto_real(self, ocr_cache):
        # El mismo error estaba oculto en las 94 fotos: "pridinol 50 mg", cuando
        # el pridinol es de 4 mg y el 50 es del diclofenac.
        r = identificar(ocr_cache["Fabogesic_Plen.jpeg"])
        assert r.dosis.valor == "50/4 mg"

    def test_dosis_simple_registrada_no_se_toca(self, ocr_cache):
        # NABILA 5 mg es nebivolol solo; NABILA D (5/12.5 mg) es otro producto
        # con el mismo núcleo de marca.
        r = identificar(ocr_cache["Nabila5.jpeg"])
        assert r.dosis.valor == "5 mg"

    def test_cifra_ambigua_se_rechaza(self):
        # El 4,5 está en FREVIA 160/4.5 y en FREVIA 80/4.5: no se sabe cuál es.
        r = identificar("FREVIA Budesonida Formoterol 4,5 mcg suspension para inhalacion")
        assert r.dosis is not None and r.dosis.valor is None
        assert any("combinado" in a for a in r.alertas)

    def test_dosis_combinada_leida_entera_no_cambia(self):
        r = identificar("FREVIA Budesonida Formoterol 160/4,5 mcg suspension para inhalacion")
        assert r.dosis.valor in ("160/4.5 mcg", "160/4,5 mcg")

    def test_monodroga_sin_combinados_no_cambia(self):
        r = identificar("IBUPIRAC Ibuprofeno 600 mg 10 Cápsulas Blandas")
        assert r.dosis.valor == "600 mg"

    def test_tambien_al_combinar_capturas(self):
        # La marca puede venir de una foto y la cifra de otra.
        from alma_model.pipeline import fusionar

        lecturas = [(identificar(t), t) for t in (
            "Frevia Suspensión presurizada para inhalacion oral",
            "Budesonida 160 mcg Fumarato de formoterol dihidratado",
        )]
        r = fusionar(lecturas)
        assert r.dosis is None or r.dosis.valor != "160 mcg"


class TestMarcasCortas:
    # Marcas de 1 o 2 caracteres ("T4"): se aceptan solo si el texto reproduce un
    # nombre comercial COMPLETO del registro, nunca la palabra corta sola.

    def test_t4_foto_real(self, ocr_cache):
        r = identificar(ocr_cache["T4_Montpellier50.jpeg"])
        assert r.marca.valor == "T4 MONTPELLIER"
        assert r.dosis.valor == "50 mcg"

    def test_t4_uso_real(self):
        # Lectura de la app (oct 2026): antes la marca se rechazaba en todas las tomas.
        r = identificar(
            "50 comprimidos ranurados T4 Montpellier 125 Levotiroxina Sódica "
            "125 mcg Venta bajo receta Montpellier"
        )
        assert r.marca.valor == "T4 MONTPELLIER"
        assert "125" not in r.marca.valor  # la cifra es la dosis, no la marca

    @pytest.mark.parametrize("texto", [
        "IM ampolla diclofenac 75 mg",          # IM = intramuscular
        "LA dosis habitual paracetamol 500 mg", # LA = artículo
        "SL comprimidos 1 mg",                  # SL = sublingual
        "T4 Levotiroxina 50 mcg",               # T4 sin el resto del nombre
    ])
    def test_nucleo_corto_solo_no_es_marca(self, texto):
        r = identificar(texto)
        assert r.marca is None or r.marca.valor is None or len(r.marca.valor) > 2
