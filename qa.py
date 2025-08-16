import argparse
import os
import pandas as pd
import numpy as np
import json
from glob import glob

def numeric_summary(series):
    return {
        "count": int(series.count()),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "min": float(series.min()),
        "max": float(series.max())
    }

def main():
    parser = argparse.ArgumentParser(description="QA de dataset de poker")
    parser.add_argument("--parts", type=str, required=True, help="Ruta a .parts.txt o carpeta con .parquet")
    parser.add_argument("--out", type=str, required=True, help="Directorio de salida para reportes")
    parser.add_argument("--expect_hero_stack_bb", type=str, default=None,
                        help="Rango esperado de stacks en BB, ej: '1-20' para short stack")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # Obtener lista de archivos parquet
    if args.parts.endswith(".txt"):
        with open(args.parts) as f:
            parquet_files = [line.strip() for line in f if line.strip()]
    else:
        parquet_files = sorted(glob(os.path.join(args.parts, "*.parquet")))

    if not parquet_files:
        raise SystemExit("No se encontraron archivos parquet.")

    print(f"Encontrados {len(parquet_files)} archivos parquet")

    total_rows = 0
    numeric_cols = [
        "pot", "pot_frac", "hero_stack", "to_call", "to_call_frac",
        "raise_amount", "raise_amount_frac", "hero_commit", "sims_used"
    ]
    numeric_stats = {col: [] for col in numeric_cols}
    cat_distributions = {}
    sample_rows = []

    # Parsear rango esperado de hero_stack en BB
    expected_min_bb = None
    expected_max_bb = None
    if args.expect_hero_stack_bb:
        try:
            expected_min_bb, expected_max_bb = map(float, args.expect_hero_stack_bb.split("-"))
        except Exception:
            raise SystemExit("Formato de --expect_hero_stack_bb inválido. Usa 'min-max'.")

    for file in parquet_files:
        df = pd.read_parquet(file)
        total_rows += len(df)

        # QA de duplicados en cartas
        if "hole_cards" in df.columns and "board_cards" in df.columns:
            duplicates = (df["hole_cards"] + df["board_cards"]).apply(lambda cards: len(set(cards)) != len(cards))
            if duplicates.any():
                print(f"⚠ {duplicates.sum()} manos con duplicación de cartas en {file}")

        # QA de stacks fuera de rango
        if expected_min_bb is not None and "hero_stack" in df.columns and "bb" in df.columns:
            stacks_bb = df["hero_stack"] / df["bb"]
            out_of_range = ((stacks_bb < expected_min_bb) | (stacks_bb > expected_max_bb))
            if out_of_range.any():
                print(f"⚠ {out_of_range.sum()} filas fuera de rango de stack en BB en {file}")

        # Resumen numérico
        for col in numeric_cols:
            if col in df.columns:
                numeric_stats[col].append(numeric_summary(df[col]))

        # Distribuciones categóricas
        for col in df.columns:
            if df[col].dtype == "object" or str(df[col].dtype).startswith("category"):
                dist = df[col].value_counts()
                if col not in cat_distributions:
                    cat_distributions[col] = dist
                else:
                    cat_distributions[col] = cat_distributions[col].add(dist, fill_value=0)

        # Muestra aleatoria
        sample_rows.append(df.sample(min(5, len(df)), random_state=42))

    # Guardar reportes
    summary = {
        "rows": total_rows,
        "numeric_summary": {col: {
            "count": sum(s["count"] for s in numeric_stats[col]),
            "mean": np.mean([s["mean"] for s in numeric_stats[col]]),
            "std": np.mean([s["std"] for s in numeric_stats[col]]),
            "min": min(s["min"] for s in numeric_stats[col]),
            "max": max(s["max"] for s in numeric_stats[col]),
        } for col in numeric_cols},
        "cat_files": {},
        "sample_path": os.path.join(args.out, "sample_rows.parquet")
    }

    # Guardar distribuciones
    for col, dist in cat_distributions.items():
        dist_path = os.path.join(args.out, f"dist_{col}.csv")
        dist.sort_values(ascending=False).to_csv(dist_path, header=["count"])
        summary["cat_files"][col] = dist_path

    pd.concat(sample_rows).to_parquet(summary["sample_path"])

    # Guardar resumen en JSON
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"QA terminado. Resultados en: {args.out}")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
