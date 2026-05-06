"""
analisis_argo.py

Script de análisis exploratorio de datos de boyas Argo en el Mediterráneo.

Carga el CSV de mediciones, realiza una limpieza básica, deriva una variable
de superficie, calcula estadísticas por cuenca y guarda el resultado limpio.
"""

from pathlib import Path
import sys

import pandas as pd


# Rutas de entrada y salida (relativas al directorio del script)
RUTA_ENTRADA = Path("data/argo_mediterraneo.csv")
RUTA_SALIDA = Path("data/argo_limpio.csv")


def cargar_datos(ruta: Path) -> pd.DataFrame:
    """Carga el CSV de mediciones Argo desde la ruta indicada.

    Args:
        ruta: Ruta al archivo CSV de entrada.

    Returns:
        DataFrame con las mediciones cargadas.

    Raises:
        FileNotFoundError: Si el archivo no existe en la ruta dada.
    """
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {ruta}")
    return pd.read_csv(ruta)


def resumen_inicial(df: pd.DataFrame) -> None:
    """Imprime un resumen del DataFrame: dimensiones y nulos por columna.

    Args:
        df: DataFrame a resumir.
    """
    filas, columnas = df.shape
    print("=" * 50)
    print("RESUMEN INICIAL")
    print("=" * 50)
    print(f"Número de filas:    {filas}")
    print(f"Número de columnas: {columnas}")

    # Calcular nulos absolutos y porcentaje por columna
    nulos = df.isnull().sum()
    nulos_pct = (nulos / len(df) * 100).round(2)
    resumen_nulos = pd.DataFrame({"nulos": nulos, "porcentaje (%)": nulos_pct})

    print("\nNulos por columna:")
    print(resumen_nulos)
    print()


def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina filas con NaN en temperature o salinity.

    Args:
        df: DataFrame original.

    Returns:
        Nuevo DataFrame sin filas con NaN en las columnas críticas.
    """
    filas_iniciales = len(df)
    df_limpio = df.dropna(subset=["temperature", "salinity"]).copy()
    filas_eliminadas = filas_iniciales - len(df_limpio)
    print(f"Filas eliminadas por NaN en temperature/salinity: {filas_eliminadas}")
    return df_limpio


def anyadir_is_surface(df: pd.DataFrame, umbral: float = 50.0) -> pd.DataFrame:
    """Añade la columna booleana is_surface (True si depth < umbral).

    Args:
        df: DataFrame con la columna 'depth'.
        umbral: Profundidad máxima en metros para considerar superficie.

    Returns:
        DataFrame con la nueva columna 'is_surface'.
    """
    df = df.copy()
    df["is_surface"] = df["depth"] < umbral
    n_superficie = df["is_surface"].sum()
    print(f"Mediciones de superficie (depth < {umbral} m): {n_superficie}")
    return df


def estadisticas_por_cuenca(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula temperatura y salinidad medias agrupadas por cuenca.

    Args:
        df: DataFrame que debe contener las columnas 'basin', 'temperature'
            y 'salinity'.

    Returns:
        DataFrame con las medias por cuenca, ordenado por temperatura
        media descendente.
    """
    stats = (
        df.groupby("basin")
        .agg(
            temperatura_media=("temperature", "mean"),
            salinidad_media=("salinity", "mean"),
            n_mediciones=("temperature", "size"),
        )
        .round(3)
        .sort_values("temperatura_media", ascending=False)
    )

    print("\n" + "=" * 50)
    print("ESTADÍSTICAS POR CUENCA")
    print("=" * 50)
    print(stats)
    return stats


def guardar_datos(df: pd.DataFrame, ruta: Path) -> None:
    """Guarda el DataFrame limpio en formato CSV.

    Args:
        df: DataFrame a guardar.
        ruta: Ruta de salida del archivo CSV.
    """
    # Crear el directorio de destino si no existe
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False)
    print(f"\nDataFrame limpio guardado en: {ruta}")


def main() -> int:
    """Función principal: orquesta todo el pipeline de análisis."""
    try:
        # 1. Cargar datos
        df = cargar_datos(RUTA_ENTRADA)

        # 2. Resumen inicial (filas, columnas, nulos)
        resumen_inicial(df)

        # 3. Limpieza: eliminar NaN en columnas críticas
        df = limpiar_datos(df)

        # 4. Crear columna is_surface
        df = anyadir_is_surface(df, umbral=50.0)

        # 5. Estadísticas por cuenca
        estadisticas_por_cuenca(df)

        # 6. Guardar resultado
        guardar_datos(df, RUTA_SALIDA)

        return 0

    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except KeyError as e:
        print(f"ERROR: Falta una columna esperada en el CSV: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())