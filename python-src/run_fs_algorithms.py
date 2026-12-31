#!/usr/bin/env python3
"""Ejecuta MH y FMH sobre un ARFF; discretiza los predictores numéricos con RFMSU."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.io import arff

from mh import MH
from fmh import FMH


def load_arff(path, class_index=-1, discretize_numeric=True):
    """Lee un ARFF denso y prepara X e y para MH y FMH.

    Por defecto discretiza los predictores numéricos mediante el método
    supervisado de Fayyad e Irani (RFMSU). Los nominales se codifican como
    categorías enteras. La clase se codifica, pero nunca se discretiza.
    Si discretize_numeric=False, los valores numéricos también se tratan
    como categorías; usar únicamente cuando ya estén discretizados.
    El DataFrame original se conserva para visualizar los datos reducidos.
    """
    records, metadata = arff.loadarff(path)
    df = pd.DataFrame(records)
    n_columns = df.shape[1]

    if df.empty or n_columns < 2:
        raise ValueError("El ARFF debe contener instancias, atributos y clase.")
    if not -n_columns <= class_index < n_columns:
        raise ValueError("Índice de la clase fuera de rango.")
    class_index %= n_columns

    class_name = df.columns[class_index]
    feature_names = [name for i, name in enumerate(df.columns) if i != class_index]
    encoded = pd.DataFrame(index=df.index)
    numeric_features = []

    for name in df.columns:
        kind = metadata[name][0]

        if kind == "nominal":
            df[name] = df[name].map(
                lambda v: v.decode("utf-8") if isinstance(v, bytes) else v
            )
            if df[name].isna().any() or df[name].eq("?").any():
                raise ValueError(f"Hay valores perdidos en {name!r}.")
        elif kind == "numeric":
            values = df[name].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Hay valores perdidos o no finitos en {name!r}.")
            if name != class_name and discretize_numeric:
                numeric_features.append(name)
                continue
        else:
            raise ValueError(f"Tipo de atributo ARFF no soportado: {kind!r}.")

        # Los datos nominales, la clase y los datos ya discretizados
        # se codifican como enteros consecutivos, desde cero.
        encoded[name] = pd.factorize(df[name], sort=True)[0].astype(np.int64)

    y = encoded[class_name].to_numpy(dtype=np.int64)

    if numeric_features:
        try:
            from rfmsu.disc_utils import FayyadIranisDiscretization
        except ModuleNotFoundError as exc:
            if exc.name != "rfmsu":
                raise
            from disc_utils import FayyadIranisDiscretization

        X_numeric = df[numeric_features].to_numpy(dtype=float)
        discretizer = FayyadIranisDiscretization(X_numeric, y)
        X_discrete = discretizer.model.transform(X_numeric)

        for j, name in enumerate(numeric_features):
            encoded[name] = X_discrete[:, j].astype(np.int64)

    # Restaurar el orden de atributos del ARFF, incluso en datos mixtos.
    X = encoded[feature_names].to_numpy(dtype=np.int64)
    return df, X, y, feature_names, class_name


def run_algorithm(algorithm, X, y, repeats=1, warmup=False, **kwargs):
    """Devuelve la solución y los tiempos de search(), en segundos."""
    if warmup:
        algorithm(X, y, **kwargs).search()

    times = []
    reference_features = None
    for _ in range(repeats):
        model = algorithm(X, y, **kwargs)
        start = perf_counter()
        solution = model.search()
        times.append(perf_counter() - start)

        current_features = solution.getFeatures()
        if reference_features is None:
            reference_features = current_features
        elif current_features != reference_features:
            raise RuntimeError("Distintos conjuntos seleccionados entre repeticiones.")

    return solution, times


def show_result(name, solution, times, df, feature_names, class_name, rows):
    indices = solution.getFeatures()
    selected_names = [feature_names[i] for i in indices]
    reduced = df[selected_names + [class_name]]

    print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
    print(f"Atributos seleccionados: {len(indices)} / {len(feature_names)}")
    print(f"Índices (base 0, sin la clase): {indices}")
    print(f"Nombres: {selected_names}")
    print(f"Score: {solution.getScore()}")
    print(f"Tiempo de ejecución (mediana): {median(times):.6f} s")
    if len(times) > 1:
        print("Tiempos de las repeticiones (s):", [round(t, 6) for t in times])
    print(f"Dataset reducido: {len(reduced)} instancias x {len(indices)} atributos + clase")
    print(reduced.to_string(index=False) if rows == 0 else reduced.head(rows).to_string(index=False))
    return reduced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Ruta del fichero ARFF")
    parser.add_argument("--already-discrete", action="store_true",
                        help="No aplicar Fayyad-Irani; tratar los valores existentes como categorías")
    parser.add_argument("--class-index", type=int, default=-1,
                        help="Índice de la clase, base 0 (por defecto, última columna)")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="Umbral de relevancia de FMH (por defecto: 0.0)")
    parser.add_argument("--log-threshold", action="store_true",
                        help="Activa el umbral automático de FMH")
    parser.add_argument("--repeats", type=int, default=1,
                        help="Número de ejecuciones medidas de cada algoritmo")
    parser.add_argument("--warmup", action="store_true",
                        help="Ejecuta cada algoritmo una vez antes de medirlo")
    parser.add_argument("--rows", type=int, default=5,
                        help="Filas de cada dataset reducido que se muestran (0: todas)")
    parser.add_argument("--output-dir", type=Path,
                        help="Opcional: directorio para guardar los datasets reducidos en CSV")
    args = parser.parse_args()

    if args.repeats < 1 or args.rows < 0:
        parser.error("--repeats debe ser >= 1 y --rows debe ser >= 0.")

    df, X, y, feature_names, class_name = load_arff(
        args.dataset, args.class_index, discretize_numeric=not args.already_discrete
    )
    print(f"Dataset: {args.dataset}")
    print(f"Instancias: {X.shape[0]} | Atributos: {X.shape[1]} | Clase: {class_name}")

    mh_solution, mh_times = run_algorithm(MH, X, y, args.repeats, args.warmup)
    fmh_solution, fmh_times = run_algorithm(
        FMH, X, y, args.repeats, args.warmup,
        threshold=args.threshold, log_threshold=args.log_threshold,
    )

    mh_df = show_result("MH", mh_solution, mh_times, df, feature_names, class_name, args.rows)
    fmh_df = show_result("FMH", fmh_solution, fmh_times, df, feature_names, class_name, args.rows)

    mh_selected = set(mh_solution.getFeatures())
    fmh_selected = set(fmh_solution.getFeatures())
    print(f"\n{'=' * 60}\nCOMPARACIÓN\n{'=' * 60}")
    print("Comunes:", sorted(mh_selected & fmh_selected))
    print("Solo MH:", sorted(mh_selected - fmh_selected))
    print("Solo FMH:", sorted(fmh_selected - mh_selected))
    print(f"MH:  {median(mh_times):.6f} s")
    print(f"FMH: {median(fmh_times):.6f} s")
    if median(fmh_times) > 0:
        print(f"Ratio tiempo MH / FMH: {median(mh_times) / median(fmh_times):.2f}x")

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for suffix, reduced in [("MH", mh_df), ("FMH", fmh_df)]:
            destination = args.output_dir / f"{args.dataset.stem}_{suffix}.csv"
            reduced.to_csv(destination, index=False)
            print(f"Guardado: {destination}")


if __name__ == "__main__":
    main()
