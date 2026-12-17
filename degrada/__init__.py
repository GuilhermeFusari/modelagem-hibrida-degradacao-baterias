"""degrada: previsão de saúde (SOH) e vida útil restante (RUL) de células de lítio.

Três camadas:
- ``degrada.empirical``: modelo semi-empírico calendário + ciclagem com Arrhenius (Fase 1)
- ``degrada.physics``: cenários PyBaMM com mecanismos de degradação (Fase 2)
- ``degrada.surrogate``: rede neural treinada no simulador (Fase 3)
"""

__version__ = "0.1.0"

EOL_SOH = 0.80  # fim de vida usual: 80% da capacidade nominal
