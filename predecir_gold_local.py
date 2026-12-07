"""
Ejecuta la MISMA lógica de la task `predecir_gold` del DAG, pero directo en tu entorno (.venv311).
Carga el PipelineModel guardado (NO entrena), lo aplica sobre Silver Delta y guarda las predicciones en Gold Delta.

Uso (desde la carpeta EP5_AID2504, con .venv311 activo):
    python predecir_gold_local.py
Ajusta las 3 rutas de la sección CONFIG si hace falta.
"""
import os, sys, re, time

# ---------------- CONFIG (ajusta a tu equipo) ----------------
import os, sys
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] += r"C:\hadoop\bin"
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["EP5_SILVER"] = "C:/Users/aleja/Desktop/work/outputs/silver_delta"
os.environ["EP5_BASE"]   = "C:/Users/aleja/Desktop/EP5_AID2504/work/outputs"

os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ["PATH"]

EP4_MODULE = "dag_pipeline_elt_completo"
BASE = os.environ.get("EP5_BASE", "work/outputs")
MODEL_PATH = f"{BASE}/pipeline_modelo_final"
SILVER_PATH = f"C:/Users/aleja/Desktop/work/outputs/silver_delta"
PRED_PATH = f"{BASE}/gold_predicciones_delta"

BASE = os.environ.get("EP5_BASE", "work/outputs")                      # donde está pipeline_modelo_final
FORMATO = os.environ.get("EP5_FORMATO", "delta")
# --------------------------------------------------------------

MODEL_PATH = f"{BASE}/pipeline_modelo_final"
PRED_PATH = f"{BASE}/gold_predicciones_delta"


def _n(c):
    return re.sub(r"[^a-z0-9]", "", c.lower())


def main():
    from pyspark.ml import PipelineModel
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import SparkSession, functions as F

    t0 = time.time()
    b = (SparkSession.builder.appName("Predicciones-Gold").master("local[*]")
         .config("spark.driver.memory", os.environ.get("EP5_MEM", "6g"))
         .config("spark.sql.shuffle.partitions", "64"))
    try:
        from delta import configure_spark_with_delta_pip
        b = (b.config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
              .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog"))
        spark = configure_spark_with_delta_pip(b).getOrCreate()
    except ImportError:
        spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        print("Cargando modelo:", MODEL_PATH)
        modelo = PipelineModel.load(MODEL_PATH)                     # <- carga, NO entrena
        df = spark.read.format(FORMATO).load(SILVER_PATH)
        preds = modelo.transform(df)
        claves = [c for c in df.columns if _n(c) in ("id", "severity", "state", "starttime")]
        salida = preds.select(*claves,
                              F.col("prediction").cast("int").alias("pred_severo"),
                              vector_to_array("probability")[1].alias("prob_severo"),
                              F.current_timestamp().alias("fecha_prediccion"))
        w = salida.write.format("delta" if FORMATO == "delta" else FORMATO).mode("overwrite")
        if FORMATO == "delta":
            w = w.option("overwriteSchema", "true")
        w.save(PRED_PATH)
        gold = spark.read.format(FORMATO).load(PRED_PATH)
        n = gold.count()
        n_alertas = gold.where("pred_severo = 1").count()
        print(f"Predicciones guardadas en {PRED_PATH}: {n:,} filas, {n_alertas:,} alertas 'severo' "
              f"({100*n_alertas/n:.1f}%) en {time.time()-t0:.0f} s")
        gold.show(5, truncate=False)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
