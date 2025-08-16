"""
Poker Training Environment - v1

Purpose
-------
Entorno modular y robusto para generar datasets realistas de mesas Texas Hold'em (3-9 players),
calcular EV por simulación y entrenar un modelo que reemplace heurísticas en un bot basado en OCR.

Arquitectura
-----------
- env/poker_env.py        : Motor de mesa (gestiona rondas, apuestas mínimas, showdown)
- utils/ev_calculator.py : Cálculos de equity y EV usando treys con Monte Carlo
- agents/players.py      : Agentes predefinidos (tight/loose/regular/aggressive/random)
- data/dataset_generator.py : Generador de dataset con muestreo activo + MC
- train/trainer_xgb.py   : Entrenador XGBoost, validación y export
- model/model_wrapper.py : Wrapper para cargar el modelo en producción (inferencia)
- scripts/run_generate.py : CLI para generar datos
- scripts/run_train.py    : CLI para entrenar
- requirements.txt       : dependencias sugeridas

Quickstart
---------
1. Instala dependencias (recomendado en virtualenv):
   pip install -r requirements.txt

2. Generar dataset (ejemplo):
   python scripts/run_generate.py --hands 200000 --players 6 --out data/dataset.parquet

3. Entrenar modelo:
   python scripts/run_train.py --data data/dataset.parquet --out models/xgb_model.joblib

4. Integración con el bot:
   from model.model_wrapper import ModelWrapper
   mw = ModelWrapper('models/xgb_model.joblib')
   action = mw.decide(state_dict)

Licencia / Legal
----------------
Uso educativo y offline solamente. No usar para automatizar juego en salas reales que lo prohiban.
"""
