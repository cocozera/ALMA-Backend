# Reglas determinísticas de la dosis: normalización, parseo y verbalización.
#
# La dosis nunca pasa por un modelo: todo lo que le pasa está en estas
# funciones. Por eso se prueban una por una, sin cargar ningún modelo.

from __future__ import annotations

import pytest

from alma_model.corrector import normalizar_dosis
from alma_model.pipeline import _dosis_hablada, _numero, _unidad_y_valores


class TestNormalizarDosis:
    @pytest.mark.parametrize("leido, esperado", [
        ("500 mg", "500 mg"),
        ("4O0 mg", "400 mg"),   # O leída por cero
        ("l00 mg", "100 mg"),   # l leída por uno
        ("Amg", "4mg"),         # falla real SINTROM: cifra entera mal leída
        ("2%", "2%"),
        ("25.000 UI", "25.000 UI"),
        ("2 g/100 ml", "2 g/100 ml"),
        ("5 mg/ml", "5 mg/ml"),
        ("0,5mg", "0,5mg"),
        ("50/500 mg", "50/500 mg"),
    ])
    def test_acepta_y_corrige(self, leido, esperado):
        assert normalizar_dosis(leido) == (esperado, True)

    def test_nunca_sustituye_dentro_de_la_unidad(self):
        # Si la sustitución alcanzara a la unidad, "mg" pasaría a "m9".
        valor, ok = normalizar_dosis("Smg")
        assert ok and valor == "5mg"

    @pytest.mark.parametrize("leido", [
        "600. ma",      # foto real de IBUPIRAC: unidad ilegible
        "400 my",
        "mg",
        "Lote A4521",
        "comprimidos",
        "",
    ])
    def test_rechaza_lo_que_no_es_dosis(self, leido):
        assert normalizar_dosis(leido) == (None, False)


class TestParseo:
    def test_punto_de_miles(self):
        # "25.000 UI" son veinticinco mil, no veinticinco.
        assert _numero("25.000") == 25000
        assert _numero("0.03") == 0.03

    @pytest.mark.xfail(strict=True, reason=(
        "Falla conocida: MILES_RE acepta un cero inicial, así que '0.125' "
        "(pramipexol 0,125 mg) se lee como ciento veinticinco. Solo afecta al "
        "chequeo de rango de plausibilidad. Arreglo propuesto: exigir que el "
        "primer dígito no sea cero, ^[1-9]\\d{0,2}\\.\\d{3}$."
    ))
    def test_decimal_con_cero_inicial_no_es_miles(self):
        assert _numero("0.125") == 0.125

    @pytest.mark.parametrize("dosis, unidad, valores", [
        ("500 mg", "mg", [500]),
        ("50/500 mg", "mg", [50, 500]),
        ("2 g/100 ml", "g", [2]),
        ("25.000 UI", "ui", [25000]),
        ("50 µg", "mcg", [50]),
    ])
    def test_unidad_y_valores(self, dosis, unidad, valores):
        assert _unidad_y_valores(dosis) == (unidad, valores)


class TestDosisHablada:
    @pytest.mark.parametrize("dosis, hablada", [
        ("500 mg", "500 miligramos"),
        ("1 g", "1 gramo"),
        ("2%", "2 por ciento"),
        ("25.000 UI", "25.000 unidades internacionales"),
        ("5 mg/ml", "5 miligramos por mililitro"),
        ("2 g/100 ml", "2 gramos por 100 mililitros"),
    ])
    def test_expande_la_unidad(self, dosis, hablada):
        assert _dosis_hablada(dosis) == hablada

    @pytest.mark.parametrize("dosis", ["500 mg", "0,5 mg", "25.000 UI", "2 g/100 ml"])
    def test_nunca_altera_el_numero(self, dosis):
        # La verbalización solo puede tocar la unidad: el número sale tal cual
        # quedó validado.
        numero = dosis.split()[0]
        assert _dosis_hablada(dosis).startswith(numero + " ")

    @pytest.mark.parametrize("dosis, hablada", [
        ("160/4.5 mcg", "160 y 4.5 microgramos"),
        ("50/4 mg", "50 y 4 miligramos"),
        ("100/40/10 mg", "100, 40 y 10 miligramos"),
    ])
    def test_dosis_combinada_sin_barra(self, dosis, hablada):
        # El lector de pantalla leería la barra; las cifras quedan intactas.
        assert _dosis_hablada(dosis) == hablada

    def test_forma_desconocida_queda_intacta(self):
        # Es preferible que el lector pronuncie mal la unidad a alterar un número.
        assert _dosis_hablada("3 comp") == "3 comp"
